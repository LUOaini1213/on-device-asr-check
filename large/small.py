"""The small model on the large speech list: training, listening and labels, with the same data, noise and rules as the large one.

    python -m large.small labels                                     # its own texts become the labels of the sentences with English words
    python -m large.small train small-hard --recipe hard --rate 0.0005 --batch 320
    python -m large.small train small-clean --clean --rate 0.0005 --batch 320      # the control: the same without noise
    python -m large.small hear small-hard choosing --weights runs/small-hard/mean.pt --share 0.5

The small model is a Zipformer with a CTC head, 25.3 million weights; its tables have the same names and shapes in the publisher's X-ASR code, so
that code builds it. The start is the published model, read out of its ONNX file by tune.recover. Plan: docs/design.md, section 39.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from asrcheck.mixing import RATE, read
from large import data, english, sets
from large.hear import TAIL, TEXTS
from large.public import SETTLED, use_public_code
from large.train import DEVICE, LOG_EVERY, MEAN_EVERY, PARTS, RUNS, rate_at, save
from tune import tokens
from tune.features import Fbank
from tune.paths import DATA, MODELS, read_json, write_json

START = MODELS / "small2026" / "from_onnx.pt"
SHAPE = dict(num_encoder_layers="2,2,2,2,2,2", downsampling_factor="1,2,4,8,4,2", feedforward_dim="512,768,768,768,768,768", encoder_dim="192,256,256,256,256,256",
             encoder_unmasked_dim="192,192,192,192,192,192", query_head_dim="32", pos_head_dim="4", value_head_dim="12", num_heads="4,4,4,8,4,4",
             cnn_module_kernel="31,31,15,15,15,31", pos_dim=48, causal=True)
WORDS = 11661
STEP, LEFT = 32, 128  # frames of 20 ms: 640 ms, as in the published file
TRAINING_STEPS, TRAINING_LEFT = "16,32,64,-1", "64,128,256,-1"


def build(chunks: str, left: str):
    use_public_code()
    from icefall.utils import AttributeDict
    from train import get_model, get_params

    params = get_params()
    params.update(SHAPE)
    params.update(chunk_size=chunks, left_context_frames=left, vocab_size=WORDS, blank_id=0, context_size=2, decoder_dim=512, joiner_dim=512,
                  use_transducer=False, use_ctc=True)
    return get_model(AttributeDict(params))


def weights(path: Path = START) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {k: v.float() for k, v in state.get("model", state).items()}


def collapse(best: list[int]) -> list[int]:
    """CTC: a piece that goes on over several frames is written once, and the blank not at all."""
    return [b for a, b in zip([0, *best], best) if b != a and b != 0]


@torch.inference_mode()
def texts(model, clips: list[np.ndarray], batch_seconds: float = 600.0, numbers: bool = False, half: bool = True) -> list:
    """half: 16-bit arithmetic, right on a T4 and wrong on a GTX 1650, where one text in three changes."""
    fbank, order, out = Fbank().to(DEVICE), np.argsort([len(c) for c in clips]), [""] * len(clips)
    k = 0
    while k < len(order):
        size = 1
        while k + size < len(order) and (size + 1) * (len(clips[order[k + size]]) + TAIL) <= batch_seconds * RATE:
            size += 1
        rows = order[k:k + size]
        samples = np.array([len(clips[i]) + TAIL for i in rows])
        audio = np.zeros((size, samples.max()), dtype=np.float32)
        for j, i in enumerate(rows):
            audio[j, :len(clips[i])] = clips[i]
        x, lengths = fbank(torch.from_numpy(audio).to(DEVICE), torch.from_numpy(samples).to(DEVICE))
        with torch.amp.autocast(DEVICE.type, dtype=torch.float16, enabled=half and DEVICE.type == "cuda"):
            encoded, frames = model.forward_encoder(x, lengths)
            best = model.ctc_output(encoded).argmax(-1).cpu()
        for i, row, n in zip(rows, best, frames.tolist()):
            ids = collapse(row[:n].tolist())
            out[i] = ids if numbers else tokens.decode(ids)
        k += size
    return out


def labels() -> None:
    """As large.english labels, but with the small model's own published version: what it can write today is what it must not lose."""
    folder = DATA / "speech"
    table, samples = read_json(folder / "english_all.json"), np.fromfile(folder / "english.pcm", dtype=np.int16)
    model = build(str(STEP), str(LEFT))
    model.load_state_dict(weights(), strict=True)
    clips = [samples[r["start"]:r["start"] + r["length"]].astype(np.float32) / 32768 for r in table]
    ids = texts(model.to(DEVICE).eval(), clips, numbers=True)
    kept = [{**r, "tokens": i, "text": tokens.decode(i)} for r, i in zip(table, ids) if english.WORD.search(tokens.decode(i).lower())]
    write_json(folder / "english_small.json", kept, indent=None)
    print(len(kept), "of", len(table), "recordings with English in the small model's text", [r["text"] for r in kept[:4]])


def train(args) -> None:
    folder = RUNS / args.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    speech = data.Speech(tokens.encode, english="english_small")
    noise = data.Noise(speech, args.recipe)
    batches = speech.batches(args.batch)
    steps = min(args.steps or len(batches), len(batches))
    print(speech.mandarin, "sentences,", speech.left_out, "left out,", len(speech.table) - speech.mandarin, "with English,", steps, "steps", flush=True)
    model = build(TRAINING_STEPS, TRAINING_LEFT)
    use_public_code()
    from lhotse.dataset import SpecAugment
    from optim import ScaledAdam
    from train import set_batch_count

    from icefall.utils import get_parameter_groups_with_lrs

    start = weights()
    model.load_state_dict(start, strict=True)
    model.to(DEVICE).train()
    for name, module in model.named_modules():
        if hasattr(module, "name"):
            module.name = name
    set_batch_count(model, SETTLED)
    optimiser = ScaledAdam(get_parameter_groups_with_lrs(model, lr=args.rate, include_names=True), lr=args.rate, clipping_scale=2.0)
    shares = [g["lr"] / args.rate for g in optimiser.param_groups]
    fbank = Fbank().to(DEVICE)
    augment = SpecAugment(time_warp_factor=80, num_frame_masks=10, features_mask_size=27, num_feature_masks=2, frames_mask_size=100)
    log, began, seen = (folder / "log.jsonl").open("a", encoding="utf-8", newline="\n"), time.time(), {"loss": 0.0, "pieces": 0, "sound": 0.0, "time": time.time()}
    mean, in_mean, heard = {k: torch.zeros_like(v) for k, v in start.items()}, 0, 0.0
    for number, batch in data.stream(speech, noise, batches, 0, steps, noisy_share=0.0 if args.clean else data.NOISY_SHARE):
        value = int(np.random.default_rng([data.SEED, 3, number]).integers(2**31))
        random.seed(value)
        torch.manual_seed(value)
        for group, share in zip(optimiser.param_groups, shares):
            group["lr"] = share * rate_at(number, steps, args.rate, number)
        x, lengths = fbank(torch.from_numpy(batch["audio"]).to(DEVICE), torch.from_numpy(batch["samples"]).to(DEVICE))
        where = torch.stack([torch.arange(len(x)), torch.zeros(len(x), dtype=torch.long), lengths.cpu()], dim=1).to(torch.int32)
        encoded, frames = model.forward_encoder(augment(x, where), lengths)  # 32-bit numbers, as in the second version
        sizes = torch.tensor([len(t) for t in batch["tokens"]])
        loss = torch.nn.functional.ctc_loss(model.ctc_output(encoded).float().permute(1, 0, 2), torch.tensor([t for r in batch["tokens"] for t in r]), frames.cpu(), sizes,
                                            reduction="sum", zero_infinity=True)
        assert torch.isfinite(loss), "the loss is no longer a number"
        loss.backward()
        optimiser.step()
        optimiser.zero_grad(set_to_none=True)
        step, sound = number + 1, float(batch["samples"].sum()) / RATE
        heard += sound
        seen["loss"], seen["pieces"], seen["sound"] = seen["loss"] + float(loss.detach()), seen["pieces"] + int(sizes.sum()), seen["sound"] + sound
        if step > steps * (PARTS - 2) // PARTS and (step % MEAN_EVERY == 0 or step == steps):  # the last quarter
            in_mean += 1
            for key, weight in model.state_dict().items():
                mean[key] += (weight.detach().float().cpu() - mean[key]) / in_mean
        if step % LOG_EVERY == 0 or step == steps:
            now = time.time()
            row = {"step": step, "of": steps, "loss_per_piece": round(seen["loss"] / seen["pieces"], 4), "rate": round(rate_at(step, steps, args.rate, step), 7),
                   "sound_per_second": round(seen["sound"] / (now - seen["time"]), 1), "hours_heard": round(heard / 3600, 2), "minutes": round((now - began) / 60, 1),
                   "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEVICE.type == "cuda" else 0}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
            seen = {"loss": 0.0, "pieces": 0, "sound": 0.0, "time": now}
        if step % 600 == 0:  # a run is short enough to be begun again; this is only against losing all of it
            save(folder / "latest.pt", {"model": {k: v.detach().float().cpu() for k, v in model.state_dict().items()}, "step": step})
    save(folder / "mean.pt", {"model": mean, "samples": in_mean})
    (folder / "latest.pt").unlink(missing_ok=True)
    print("finished after", round((time.time() - began) / 60, 1), "minutes", flush=True)


def hear(args) -> None:
    start = weights()
    if args.weights:
        given = [weights(p) for p in args.weights]
        start = {k: args.share * sum(g[k] for g in given) / len(given) + (1 - args.share) * v for k, v in start.items()}
        if args.save:
            torch.save({"model": start}, args.save)
    model = build(str(STEP), str(LEFT))
    model.load_state_dict(start, strict=True)
    rows = sets.recordings(args.set)
    said = texts(model.to(DEVICE).eval(), [read(p).astype(np.float32) for _, _, p in rows])
    (TEXTS / args.set).mkdir(parents=True, exist_ok=True)
    (TEXTS / args.set / f"{args.name}.jsonl").write_text("".join(json.dumps({"condition": c, "clip": k, "text": t}, ensure_ascii=False) + "\n"
                                                         for (c, k, _), t in zip(rows, said)), encoding="utf-8")
    print(args.name, args.set, len(rows), "recordings heard", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    kinds = parser.add_subparsers(dest="what", required=True)
    kinds.add_parser("labels")
    t = kinds.add_parser("train")
    t.add_argument("name")
    t.add_argument("--rate", type=float, required=True)
    t.add_argument("--batch", type=float, default=320)
    t.add_argument("--steps", type=int)
    t.add_argument("--recipe", default="hard", choices=tuple(data.RECIPES))
    t.add_argument("--clean", action="store_true")
    h = kinds.add_parser("hear")
    h.add_argument("name")
    h.add_argument("set", choices=("choosing",))
    h.add_argument("--weights", nargs="*", default=[], type=Path)
    h.add_argument("--share", type=float, default=1.0)
    h.add_argument("--save", type=Path)
    chosen = parser.parse_args()
    {"labels": lambda _: labels(), "train": train, "hear": hear}[chosen.what](chosen)
