"""The small model learns on a laptop card with 4 GB, from the labels and from the large model (docs/design.md, section 46).

    python -m large.card speech                       # the training speech of the second version, one file
    python -m large.card teacher --part 0 3           # what the large model hears in it, without noise; three processes share the work
    python -m large.card check                        # does the teacher computed here write the same text as the finished program?
    python -m large.card train NAME --rate 0.0005 --hours 32 --distance 0.5
    python -m large.card hear NAME choosing --weights .../mean.pt --share 0.5

The teacher is the finished 8-bit file of the large model and runs on the processor. Its values just before the text side (512 numbers, 25 times a
second) are turned into 128 and kept. The small model hears the same sentence with noise, and its own last values, through one table, should come
out like the teacher's without noise. The labels stay the first aim.
A run saves its full state every four minutes, ends itself when the file PAUSE is there, and the same command goes on.
Exit codes: 0 finished, 3 paused, 4 no memory, 5 the time given is over; after 3, 4 and 5 the same command goes on from the saved state.
"""
import argparse
import io
import json
import random
import sys
import tarfile
import time

import numpy as np

from asrcheck.mixing import RATE
from tune.paths import DATA, MODELS, WORK, read_json, write_json

SIZE = 128
SAVE_MINUTES = 4
PAUSE = WORK / "PAUSE"
TEACHER = MODELS / "own" / "v3" / "main-1-int8"
FOLDER = DATA / "teacher"
FRAMES = 25  # a second
CARD_SHARE = 0.75  # of the 4 GB; the browser and the screen need some, and above that Windows begins to swap
SECONDS = 75.0  # of sound with the padding in one go; four of them make a step
GOES = 4
TABLE_STEP = 0.002
HEAR_SECONDS = 100.0  # in 32 bits: the 16-bit arithmetic of a GTX 1650 changes one text in three


# --- sharing the card -------------------------------------------------------------------------------------------------
def loaded(address: str = "http://127.0.0.1:11434/api/ps") -> list[str]:
    """The language models that Ollama holds at the moment. They belong to other programs on this laptop, and those go first."""
    import urllib.request

    try:
        with urllib.request.urlopen(address, timeout=5) as reply:
            return [m["name"] for m in json.load(reply)["models"] if m.get("size_vram", 1)]  # one that runs on the processor alone is no reason to wait
    except OSError:
        return []  # Ollama does not run


def wait_for_the_card(look=loaded, now=time.time, sleep=time.sleep, quiet: float = 300.0) -> None:
    """Returns when no other model has been loaded for five minutes. While one is there it looks again every three minutes, otherwise every half minute."""
    free_since, said = None, False
    while free_since is None or now() - free_since < quiet:
        others = look() or (["nobody, but the file PAUSE is there"] if PAUSE.exists() else [])
        if others:
            free_since = None
            if not said:
                print(time.strftime("%H:%M:%S"), "waits for", ", ".join(others), flush=True)
                said = True
        elif free_since is None:
            free_since = now()
        sleep(180 if others else 30)
    print(time.strftime("%H:%M:%S"), "the card is free", flush=True)


class Watch:
    """Looks every 20 seconds, beside the work, whether another program has loaded a model."""

    def __init__(self, stop_at_once: bool = False):
        import threading

        self.others, self.stop_at_once = [], stop_at_once
        threading.Thread(target=self.look, daemon=True).start()

    def look(self) -> None:
        import os

        while not self.others:
            time.sleep(20)
            self.others = loaded()
        if self.stop_at_once:  # listening keeps nothing that would have to be saved
            print(time.strftime("%H:%M:%S"), "gives the card to", ", ".join(self.others), flush=True)
            os._exit(3)


# --- speech and teacher, on the processor -----------------------------------------------------------------------------
def speech() -> None:
    """All recordings of the second version's training lists whose sentence is in no open or closed set of any version."""
    from large.prepare import as_samples, kept_out, plain
    from tune import lists, noises

    outside, table, place, left = kept_out(), [], 0, 0
    (DATA / "speech").mkdir(parents=True, exist_ok=True)
    with (DATA / "speech" / "train.pcm").open("wb") as out:
        def add(corpus: str, name: str, text: str, sound: np.ndarray) -> None:
            nonlocal place
            out.write(sound.tobytes())
            table.append({"corpus": corpus, "name": name, "start": place, "length": len(sound), "text": text})
            place += len(sound)

        wanted = {r["file"]: r["text"] for r in read_json(lists.LISTS / "train_fleurs.json") if plain(r["text"]) not in outside}
        left += len(read_json(lists.LISTS / "train_fleurs.json")) - len(wanted)
        from scipy.io import wavfile

        with tarfile.open(DATA / "fleurs" / "train.tar.gz", "r|gz") as tar:
            for member in tar:
                name = member.name.rsplit("/", 1)[-1]
                if name in wanted:
                    rate, data = wavfile.read(io.BytesIO(tar.extractfile(member).read()))
                    add("fleurs", name, wanted[name], np.round(np.clip(noises.as_float(data, rate), -1, 1) * 32767).astype(np.int16))
        rows = {r["file"]: r for r in read_json(lists.LISTS / "train_aishell.json")}
        wanted = {k: r["text"] for k, r in rows.items() if plain(r["text"]) not in outside}
        left += len(rows) - len(wanted)
        for reader in sorted({rows[k]["reader"] for k in wanted}):
            with tarfile.open(DATA / "aishell" / "train" / f"{reader}.tar.gz", "r:gz") as tar:
                for member in tar:
                    name = member.name.rsplit("/", 1)[-1][:-4]
                    if name in wanted and member.name.endswith(".wav"):
                        add("aishell-1", name, wanted[name], as_samples(tar.extractfile(member).read()))
    write_json(DATA / "speech" / "train.json", table, indent=None)
    print(len(table), "recordings,", round(place / RATE / 3600, 2), "h,", len({r["text"] for r in table}), "different sentences;", left, "left out")


class Teacher:
    """The streaming encoder of the finished file, many sentences at once. The same steps of 480 ms and the same memory as when it runs live."""

    def __init__(self, threads: int = 1):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        options.enable_cpu_mem_arena = False  # memory is short on the laptop
        self.run = onnxruntime.InferenceSession(str(TEACHER / "encoder.int8.onnx"), options, providers=["CPUExecutionProvider"])
        about = self.run.get_modelmeta().custom_metadata_map
        self.take, self.step = int(about["T"]), int(about["decode_chunk_len"])
        self.states = self.run.get_inputs()[1:]
        self.names = [o.name for o in self.run.get_outputs()]
        assert self.names[1:] == [f"new_{s.name}" for s in self.states], "states in another order"

    def values(self, clips: list[np.ndarray], tail: bool = False) -> list[np.ndarray]:
        """For each sound (floats up to 1) its frames of 512 numbers. tail: also those of the second after it, in which the last characters are written."""
        import torch

        from tune.features import Fbank

        with torch.inference_mode():
            samples = torch.tensor([len(c) + RATE for c in clips])
            audio = torch.zeros(len(clips), int(samples.max()))
            for k, c in enumerate(clips):
                audio[k, :len(c)] = torch.from_numpy(np.asarray(c, dtype=np.float32))
            features = Fbank()(audio, samples)[0].numpy()
        state = {s.name: np.zeros([len(clips) if d == "N" else d for d in s.shape], dtype=np.int64 if "int64" in s.type else np.float32) for s in self.states}
        out = []
        for start in range(0, features.shape[1] - self.take + 1, self.step):
            made = self.run.run(None, {"x": features[:, start:start + self.take], **state})
            out.append(made[0])
            state = {s.name: v for s, v in zip(self.states, made[1:])}
        out = np.concatenate(out, axis=1)
        return [out[k, :int(np.ceil((len(c) / RATE + tail) * FRAMES))] for k, c in enumerate(clips)]


def by_length(table: list[dict], size: int) -> list[list[int]]:
    order = sorted(range(len(table)), key=lambda i: table[i]["length"])
    return [order[k:k + size] for k in range(0, len(order), size)]


def teacher(part: int, of: int, more: bool = False, size: int = 8) -> None:
    """more: the sentences of AISHELL-1 that were added for the laptop, in files of their own."""
    from large.data import unpack

    table = read_json(DATA / "speech" / ("more.json" if more else "train.json"))
    samples = np.memmap(DATA / "speech" / "more.flac", dtype=np.uint8, mode="r") if more else np.memmap(DATA / "speech" / "train.pcm", dtype=np.int16, mode="r")

    def sound(i: int) -> np.ndarray:
        row = table[i]
        return unpack(samples, row) if more else samples[row["start"]:row["start"] + row["length"]].astype(np.float32) / 32768

    model = Teacher()
    FOLDER.mkdir(parents=True, exist_ok=True)
    if not (FOLDER / "turn.npz").exists():
        assert part == 0 and not more, "the first process works out the turn to 128 numbers; start it alone first"
        some = np.random.default_rng(7).choice(len(table), 160, replace=False)
        values = np.concatenate([v for k in range(0, 160, size) for v in model.values([sound(int(i)) for i in some[k:k + size]])]).astype(np.float64)
        middle = values.mean(0)
        strength, axes = np.linalg.eigh(np.cov((values - middle).T))
        strength, axes = strength[::-1][:SIZE], axes[:, ::-1][:, :SIZE]
        np.savez(FOLDER / "turn.npz", middle=middle.astype(np.float32), turn=(axes / np.sqrt(strength.sum())).astype(np.float32), kept=strength.sum() / np.trace(np.cov((values - middle).T)))
        print("128 numbers keep", round(100 * float(np.load(FOLDER / "turn.npz")["kept"]), 1), "% of the spread", flush=True)
        if of > 1:
            return
    turn = np.load(FOLDER / "turn.npz")
    path, began, heard = FOLDER / f"{'more' if more else 'part'}-{part}", time.time(), 0.0
    done = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()] if path.with_suffix(".jsonl").exists() else []
    have, place = {r["i"] for r in done}, sum(r["frames"] for r in done)
    with path.with_suffix(".f16").open("r+b" if done else "wb") as out, path.with_suffix(".jsonl").open("a", encoding="utf-8") as index:
        out.seek(place * SIZE * 2)
        for number, rows in enumerate(by_length(table, size)):
            rows = [i for i in rows if i not in have]
            if number % of != part or not rows:
                continue
            if PAUSE.exists():
                print("paused", flush=True)
                sys.exit(3)
            for i, v in zip(rows, model.values([sound(i) for i in rows])):
                small = ((v - turn["middle"]) @ turn["turn"]).astype(np.float16)
                out.write(small.tobytes())
                index.write(json.dumps({"i": i, "frames": len(small)}) + "\n")
                heard += table[i]["length"] / RATE
            out.flush()
            index.flush()
            if number // of % 20 == 0:
                print(round(heard / 3600, 2), "h heard,", round(heard / (time.time() - began), 1), "seconds of sound per second", flush=True)
    print("part", part, "done", flush=True)


class Lessons:
    """The teacher's numbers for each training sentence.

    heard: for each group of files the names of the recordings in the order in which the teacher heard them. table: the recordings in the order of the training. The
    two differ, because the training leaves out sentences with a character the model does not know, so a lesson is looked up by the name of its recording.
    """

    def __init__(self, heard: dict[str, list[str]], table: list[dict]):
        found = {}
        for group, names in heard.items():
            assert len(set(names)) == len(names) and not set(names) & set(found), "a recording is there twice"
            for path in sorted(FOLDER.glob(f"{group}-*.jsonl")):
                values, place = np.memmap(path.with_suffix(".f16"), dtype=np.float16, mode="r").reshape(-1, SIZE), 0
                for row in map(json.loads, path.read_text().splitlines()):
                    found[names[row["i"]]] = (values, place, row["frames"])
                    place += row["frames"]
        self.where = {k: found[r["name"]] for k, r in enumerate(table) if r["name"] in found}
        for k, (_, _, frames) in self.where.items():
            assert abs(frames - table[k]["length"] / RATE * FRAMES) < 1.5, f"the lesson of {table[k]['name']} has another length"
        self.missing = len(table) - len(self.where)

    def batch(self, rows: list[int], frames: int) -> tuple[np.ndarray, np.ndarray]:
        """Numbers and a mask, both cut or filled up to the frames of the small model."""
        out, mask = np.zeros((len(rows), frames, SIZE), dtype=np.float32), np.zeros((len(rows), frames), dtype=bool)
        for k, i in enumerate(rows):
            if i in self.where:
                values, place, count = self.where[i]
                count = min(count, frames)
                out[k, :count], mask[k, :count] = values[place:place + count], True
        return out, mask


def check(count: int = 24) -> None:
    """The teacher's values, written down with the finished file's own text side, against the text of the finished program."""
    import onnxruntime

    from large.live import engine_of
    from large.sets import recordings
    from asrcheck.mixing import read

    rows = [r for r in recordings("choosing") if r[0] == "quiet"][:count]
    model, table = Teacher(), dict(line.rsplit(" ", 1)[::-1] for line in (TEACHER / "tokens.txt").read_text(encoding="utf-8").splitlines())
    parts = {p: onnxruntime.InferenceSession(str(next(TEACHER.glob(f"{p}*.onnx"))), providers=["CPUExecutionProvider"]) for p in ("decoder", "joiner")}
    sounds = [read(p).astype(np.float32) for _, _, p in rows]
    engine, same = engine_of("main-1-int8"), 0
    for sound, values in zip(sounds, model.values(sounds, tail=True)):
        said = [0, 0]
        text = parts["decoder"].run(None, {"y": np.array([said[-2:]], dtype=np.int64)})[0]
        for frame in values:
            best = int(parts["joiner"].run(None, {"encoder_out": frame[None], "decoder_out": text})[0].argmax())
            if best:  # not "nothing said"
                said.append(best)
                text = parts["decoder"].run(None, {"y": np.array([said[-2:]], dtype=np.int64)})[0]
        from asrcheck.textnorm import normalise

        mine, theirs = "".join(table[str(n)] for n in said[2:]).replace("\u2581", ""), engine.transcribe(sound)["text"]
        same += normalise(mine) == normalise(theirs)
    print("same text for", same, "of", count)


# --- training on the card ---------------------------------------------------------------------------------------------
def small_model(chunks: str | None = None, left: str | None = None):
    from tune.model import PUBLISHED, build, fill, weights

    model = build(**({"chunk": chunks, "left": left} if chunks else {}))
    start = {k: v.float() for k, v in weights(PUBLISHED["small2026"]).items()}
    fill(model, start)
    return model, {k: v.clone() for k, v in model.state_dict().items()}


def check_start(count: int = 40) -> None:
    """Is the start really the published small model? The same recordings, quiet and in strong noise, on the card and in the published 32-bit file.
    On 29 December a file with the second version's trained weights lay in its place; only its missing English gave it away."""
    from asrcheck.mixing import read
    from asrcheck.scoring import count as errors
    from asrcheck.textnorm import normalise
    from large import small
    from large.sets import recordings
    from tune import listen
    from tune.model import ONNX

    rows = [r for r in recordings("choosing") if r[0] in ("quiet", "street_strong", "english")]
    rows = [rows[i] for i in sorted(np.random.default_rng(11).choice(len(rows), count, replace=False))]
    sounds = [read(p).astype(np.float32) for _, _, p in rows]
    engine = listen.load("ctc", ONNX["small2026"])
    published = [normalise(engine.transcribe(s)["text"]) for s in sounds]
    mine = [normalise(t) for t in small.texts(small_model(str(small.STEP), str(small.LEFT))[0].cuda().eval(), sounds)]
    same, apart = sum(a == b for a, b in zip(mine, published)), sum(errors(a, b)["errors"] for a, b in zip(published, mine))
    print("same text for", same, "of", count, "- characters apart:", apart, "of", sum(map(len, published)))
    assert same >= 0.95 * count, "this is not the published small model"


def lead(model, table, speech, noise, lessons, batches, fbank, augment) -> float:
    """The table from the small model's 256 last numbers to the teacher's 128, by least squares on some batches as they come in training: with noise,
    and with the parts of the values that the model hides at random while it learns. Returns the distance that is left for a frame."""
    import torch

    from large import data

    a, b, square, frames = torch.zeros(257, 257, dtype=torch.float64), torch.zeros(257, SIZE, dtype=torch.float64), 0.0, 0
    with torch.no_grad():
        for k, rows in enumerate(batches):
            batch = data.make_batch(speech, noise, rows, 10**6 + k)
            x, lengths = fbank(torch.from_numpy(batch["audio"]).cuda(), torch.from_numpy(batch["samples"]).cuda())
            encoded, _ = model.forward_encoder(augment(x, feature_lens=lengths.cpu()), lengths)
            want, mask = lessons.batch(rows, encoded.shape[1])
            x = encoded.float().cpu()[torch.from_numpy(mask)].double()
            x, y = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], dim=1), torch.from_numpy(want[mask]).double()
            a, b, square, frames = a + x.T @ x, b + x.T @ y, square + float((y**2).sum()), frames + len(y)
        found = torch.linalg.solve(a + 1e-3 * a.diagonal().mean() * torch.eye(257, dtype=torch.float64), b)
        table.weight.copy_(found[:256].T.float())
        table.bias.copy_(found[256].float())
    return (square - 2 * float((found * b).sum()) + float((found * (a @ found)).sum())) / frames


def choose(speech, only: str | None, hours: float | None) -> None:
    """For the controls: only one corpus, and of it so many hours, drawn with a fixed seed. The sentences with English words stay."""
    kept = [r for r in speech.table[:speech.mandarin] if not only or r["corpus"] == only]
    if hours:
        drawn, total = [], 0.0
        for k in np.random.default_rng(20261230).permutation(len(kept)):
            if total >= hours * 3600:
                break
            drawn.append(int(k))
            total += kept[k]["length"] / RATE
        kept = [kept[k] for k in sorted(drawn)]
    speech.table, speech.mandarin = kept + speech.table[speech.mandarin:], len(kept)


def lists_heard(more: bool) -> dict[str, list[str]]:
    return {group: [r["name"] for r in read_json(DATA / "speech" / f"{name}.json")] for group, name in (("part", "train"), ("more", "more"))[:1 + more]}


def train(args) -> None:
    import torch

    import tune.model  # noqa: F401  puts stand-ins where the package wants tools that are not here; it has to come first
    from atdataset import SpecAugment
    from zipformer.modules.optim import ScaledAdam
    from zipformer.utils.utils import get_parameter_groups_with_lrs

    from large import data
    from large.train import LOG_EVERY, MEAN_EVERY, PARTS, RUNS, rate_at, save
    from tune import tokens
    from tune.features import Fbank

    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(CARD_SHARE)
    folder = RUNS / args.name
    folder.mkdir(parents=True, exist_ok=True)
    speech = data.Speech(tokens.encode, english="english_small", more=args.more)
    if args.only or args.draw:
        choose(speech, args.only, args.draw)
    noise, passes = data.Noise(speech, args.recipe), 1
    hours = sum(r["length"] for r in speech.table[:speech.mandarin]) / RATE / 3600
    batches = speech.batches(SECONDS, max(passes, int(np.ceil((args.hours or hours) / hours))))
    if args.hours:
        total, kept = 0.0, []
        for b in batches:
            if total >= args.hours * 3600:
                break
            kept.append(b)
            total += sum(speech.table[i]["length"] for i in b) / RATE
        batches = kept
    steps = len(batches) // GOES
    lessons = Lessons(lists_heard(args.more), speech.table[:speech.mandarin]) if args.distance else None
    model, start = small_model()
    model.cuda().train()
    for name, module in model.named_modules():
        if hasattr(module, "batch_count"):
            module.batch_count = 100000.0
        if hasattr(module, "name"):
            module.name = name
    places = {str(t.device) for t in (*model.parameters(), *model.buffers())}
    assert places == {"cuda:0"}, f"a part of the model is not on the card: {places}"
    print(speech.mandarin, "recordings,", round(hours, 2), "h,", speech.left_out, "left out,", len(speech.table) - speech.mandarin, "with English,", steps, "steps,",
          "every part of the model on the card;", f"{lessons.missing} without a lesson" if lessons else "no teacher", flush=True)
    fbank = Fbank().cuda()
    table = torch.nn.Linear(256, SIZE).cuda()
    groups = get_parameter_groups_with_lrs(model, lr=args.rate, include_names=True)
    optimiser = ScaledAdam(groups, lr=args.rate, clipping_scale=2.0)
    shares = [g["lr"] / args.rate for g in optimiser.param_groups]
    # Stretching the time would move the small model's frames away from the teacher's, so it is left out in every run, also in the ones without teacher.
    augment = SpecAugment(time_warp_factor=0, num_frame_masks=10, features_mask_size=27, num_feature_masks=2, frames_mask_size=100, max_frames_mask_fraction=0.15, p=0.9)
    if lessons and not (folder / "state.pt").exists():
        taught = [b for b in batches if sum(i in lessons.where for i in b) > len(b) // 2][:60]
        print("distance for a frame before the training:", round(lead(model, table, speech, noise, lessons, taught, fbank, augment), 3), flush=True)
    # The table's numbers are small and the model's values large. A usual step of 0.001 threw the distance from 0.8 to 6.5, so a step is a share of their size.
    other = torch.optim.Adam([{"params": [t], "lr": TABLE_STEP * float(t.detach().square().mean().sqrt())} for t in table.parameters()])
    same = {"rate": args.rate, "distance": args.distance, "recipe": args.recipe, "steps": steps, "more": args.more, "only": args.only, "draw": args.draw}
    step = in_mean = 0
    mean, heard, spent = {k: torch.zeros_like(v) for k, v in start.items()}, 0.0, 0.0
    latest = folder / "state.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        assert state["same"] == same, f"this folder holds a run with other settings: {state['same']}"
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        table.load_state_dict(state["table"])
        other.load_state_dict(state["other"])
        step, in_mean, mean, heard, spent = (state[k] for k in ("step", "in_mean", "mean", "heard", "spent"))
        del state
        print("goes on at step", step, flush=True)
    log, began, saved = (folder / "log.jsonl").open("a", encoding="utf-8", newline="\n"), time.time(), time.time()

    def keep() -> None:
        save(latest, dict(same=same, model=model.state_dict(), optimiser=optimiser.state_dict(), table=table.state_dict(), other=other.state_dict(), step=step, in_mean=in_mean,
                          mean=mean, heard=heard, spent=spent + time.time() - began))

    seen, watch = {"loss": 0.0, "pieces": 0, "far": 0.0, "frames": 0, "sound": 0.0, "time": time.time()}, Watch()
    for number, batch in data.stream(speech, noise, batches, step * GOES, steps * GOES, noisy_share=0.0 if args.clean else data.NOISY_SHARE):
        value = int(np.random.default_rng([data.SEED, 4, number]).integers(2**31))
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)
        rows = batches[number]
        x, lengths = fbank(torch.from_numpy(batch["audio"]).cuda(), torch.from_numpy(batch["samples"]).cuda())
        encoded, frames = model.forward_encoder(augment(x, feature_lens=lengths.cpu()), lengths)
        sizes = torch.tensor([len(t) for t in batch["tokens"]])
        loss = torch.nn.functional.ctc_loss(model.ctc_output(encoded).float().permute(1, 0, 2), torch.tensor([t for r in batch["tokens"] for t in r]), frames.cpu(), sizes,
                                            reduction="sum", zero_infinity=True)
        assert torch.isfinite(loss), "the loss is no longer a number"
        seen["loss"], seen["pieces"] = seen["loss"] + float(loss.detach()), seen["pieces"] + int(sizes.sum())
        if lessons:
            want, mask = lessons.batch(rows, encoded.shape[1])
            mask = torch.from_numpy(mask).cuda()
            far = ((table(encoded.float()) - torch.from_numpy(want).cuda()) ** 2).sum(-1)[mask].sum()  # the teacher's numbers have a spread of about 1 in all
            loss = loss + args.distance * far
            seen["far"], seen["frames"] = seen["far"] + float(far.detach()), seen["frames"] + int(mask.sum())
        loss.backward()
        sound = float(batch["samples"].sum()) / RATE
        heard, seen["sound"] = heard + sound, seen["sound"] + sound
        if number % GOES != GOES - 1:
            continue
        for group, share in zip(optimiser.param_groups, shares):
            group["lr"] = share * rate_at(step, steps, args.rate, step)
        optimiser.step()
        optimiser.zero_grad(set_to_none=True)
        other.step()
        other.zero_grad(set_to_none=True)
        step += 1
        if step > steps * (PARTS - 2) // PARTS and (step % MEAN_EVERY == 0 or step == steps):  # the last quarter
            in_mean += 1
            for key, weight in model.state_dict().items():
                mean[key] += (weight.detach().float().cpu() - mean[key]) / in_mean
        if step % LOG_EVERY == 0 or step == steps:
            now = time.time()
            row = {"step": step, "of": steps, "loss_per_piece": round(seen["loss"] / seen["pieces"], 4), "distance": round(seen["far"] / max(1, seen["frames"]), 4),
                   "rate": round(rate_at(step, steps, args.rate, step), 7), "sound_per_second": round(seen["sound"] / (now - seen["time"]), 1), "hours_heard": round(heard / 3600, 2),
                   "minutes": round((spent + now - began) / 60, 1), "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
            seen = {"loss": 0.0, "pieces": 0, "far": 0.0, "frames": 0, "sound": 0.0, "time": now}
        if time.time() - saved > 60 * SAVE_MINUTES or PAUSE.exists() or watch.others or (args.minutes and time.time() - began > 60 * args.minutes):
            keep()
            saved = time.time()
            if PAUSE.exists() or watch.others:
                print(time.strftime("%H:%M:%S"), "paused at step", step, *(["gives the card to", ", ".join(watch.others)] if watch.others else []), flush=True)
                sys.exit(3)
            if args.minutes and time.time() - began > 60 * args.minutes:
                print("the time given is over at step", step, flush=True)
                sys.exit(5)
    save(folder / "mean.pt", {"model": mean, "samples": in_mean})
    latest.unlink(missing_ok=True)
    print("finished after", round((spent + time.time() - began) / 60, 1), "minutes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    kinds = parser.add_subparsers(dest="what", required=True)
    kinds.add_parser("speech")
    kinds.add_parser("check")
    kinds.add_parser("labels")
    kinds.add_parser("start")
    t = kinds.add_parser("teacher")
    t.add_argument("--part", nargs=2, type=int, default=(0, 1))
    t.add_argument("--more", action="store_true", help="the added sentences of AISHELL-1")
    t = kinds.add_parser("train")
    t.add_argument("name")
    t.add_argument("--rate", type=float, required=True)
    t.add_argument("--hours", type=float, help="of sound to hear; without it one pass")
    t.add_argument("--distance", type=float, default=0.0, help="weight of coming near the teacher")
    t.add_argument("--recipe", default="first")
    t.add_argument("--more", action="store_true", help="also the added sentences of AISHELL-1")
    t.add_argument("--clean", action="store_true")
    t.add_argument("--only", choices=("fleurs", "aishell-1"), help="only this corpus")
    t.add_argument("--draw", type=float, help="so many hours of the speech, drawn at random")
    t.add_argument("--minutes", type=float, help="stop after so many minutes and keep the state")
    h = kinds.add_parser("hear")
    h.add_argument("name")
    h.add_argument("set", choices=("choosing",))
    h.add_argument("--weights", nargs="*", default=[])
    h.add_argument("--share", type=float, default=1.0)
    h.add_argument("--save")
    args = parser.parse_args()
    if args.what in ("labels", "hear", "start", "train"):
        wait_for_the_card()
    if args.what in ("labels", "hear", "start"):
        Watch(stop_at_once=True)
        import torch

        from large import small

        torch.cuda.set_per_process_memory_fraction(CARD_SHARE)
        small.build = lambda chunks, left: small_model(chunks, left)[0]  # the package builds the same tables as the publisher's code, which needs Linux
        whole = small.texts
        small.texts = lambda model, clips, numbers=False: whole(model, clips, batch_seconds=HEAR_SECONDS, numbers=numbers, half=False)
        {"labels": lambda _: small.labels(), "start": lambda _: check_start(), "hear": small.hear}[args.what](args)
    else:
        try:
            {"speech": lambda _: speech(), "check": lambda _: check(), "teacher": lambda a: teacher(*a.part, more=a.more), "train": train}[args.what](args)
        except RuntimeError as error:  # other programs took the memory; the runner begins again from the last state
            if "out of memory" not in str(error) and "not enough memory" not in str(error):
                raise
            print("no memory:", str(error).splitlines()[0][:160], flush=True)
            sys.exit(4)


if __name__ == "__main__":
    main()
