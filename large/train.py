"""Train the large model further on one graphics card.

    python -m large.train main-1 --rate 0.0002 --batch 240            # one pass; the same command goes on after a stop
    python -m large.train main-3 --rate 0.0002 --batch 240 --passes 3
    python -m large.train trial-a --rate 0.0002 --batch 240 --steps 300   # a short trial on the first batches of the same order
    python -m large.train timing --batch 240 --steps 12 --no-save         # speed and memory

Weights go to ASR_WORK/work/v3/runs/<name>: state.pt (everything, to go on on the same machine), carry.pt (small, to go on on another one),
part-1.pt to part-8.pt (mean weights of each eighth of the run), last.pt and log.jsonl.
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from asrcheck.mixing import RATE
from large import carry
from large.data import SEED, Noise, Speech, stream
from large.public import SETTLED, START, encode, load, use_public_code, words
from tune.features import Fbank
from tune.paths import WORK

RUNS = WORK / "work" / "v3" / "runs"
MAIN_STEP = 24  # frames of 20 ms: 480 ms
LEAST_LEFT = 56  # frames of memory that the model needs at least, counted in whole steps
SIMPLE_LOSS, PRUNE = 0.5, 5
WARM_UP, END_RATE = 50, 0.1
PARTS = 8
SAVE_EVERY, LOG_EVERY, MEAN_EVERY = 100, 10, 20
MOST_FAILURES = 20
FROZEN = ["decoder", "joiner", "simple_am_proj", "simple_lm_proj"]  # the text side stays as published
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # the processor is only for tests


class NotANumber(ArithmeticError):
    """The loss of a batch is infinite or undefined."""


def rate_at(step: int, steps: int, start: float, since: int) -> float:
    """Up over the first 50 steps, then down along half a cosine to a tenth. `since`: steps since the optimiser was new."""
    down = END_RATE + (1 - END_RATE) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
    return start * down * min(1.0, 0.1 + 0.9 * since / WARM_UP)


def draw_step(rng: random.Random, settings: dict) -> tuple[int, int]:
    """480 ms in half of the batches; otherwise one of the other steps of the original training. The memory is one the step allows."""
    steps, memory = ([int(v) for v in settings[k].split(",")] for k in ("chunk_size", "left_context_frames"))
    step = MAIN_STEP if rng.random() < 0.5 else rng.choice([s for s in steps if s != MAIN_STEP])
    return step, rng.choice([m for m in memory if m == -1 or step == -1 or max(m // step, 1) * step >= LEAST_LEFT])


def save(path: Path, state: dict) -> None:
    """Write beside the old file first, so that a crash never leaves half a file."""
    part = path.with_suffix(".part")
    torch.save(state, part)
    os.replace(part, path)


def losses_beside_the_start(model, teacher, x, clean, lengths, tokens, weight: float) -> tuple[torch.Tensor, torch.Tensor]:
    """How far the trained model, hearing the noise, is from the untouched start, hearing the same sentence without it.

    Compared is what the joiner gets from the encoder, for every frame of 40 ms: the squared distance, divided by the spread of the start's own
    values. The joiner is the same in both, so equal values mean equal texts. Both listen in the same steps. With a weight for the labels the
    publisher's loss is added. Second value: the distance alone.
    """
    from icefall.utils import make_pad_mask

    half = dict(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda")
    with torch.no_grad(), torch.amp.autocast(**half):
        wanted, frames = teacher.forward_encoder(clean, lengths)
        wanted = teacher.joiner.encoder_proj(wanted).float()
    with torch.amp.autocast(**half):
        encoded, _ = model.forward_encoder(x, lengths)
        heard = model.joiner.encoder_proj(encoded)
    inside = ~make_pad_mask(frames)
    wanted, heard = wanted[inside], heard.float()[inside]
    distance = ((heard - wanted) ** 2).mean(dim=1).sum() / wanted.var(dim=0).mean()
    if not weight:
        return distance, distance.detach()
    import k2

    y = k2.RaggedTensor(tokens).to(x.device)
    with torch.amp.autocast(**half):
        simple, pruned = model.forward_transducer(encoded, frames, y, torch.tensor([len(t) for t in tokens], device=x.device), prune_range=PRUNE,
                                                  am_scale=0.0, lm_scale=0.25)
    return distance + weight * (SIMPLE_LOSS * simple + pruned), distance.detach()


def losses(model, x, lengths, tokens):
    """The publisher's loss: the pruned transducer loss and half of the simple one, summed over the batch."""
    import k2

    y = k2.RaggedTensor(tokens).to(x.device)
    simple, pruned, *_ = model(x=x, x_lens=lengths, y=y, prune_range=PRUNE, am_scale=0.0, lm_scale=0.25)
    return SIMPLE_LOSS * simple + pruned, pruned.detach()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--rate", type=float, default=0.0002)
    parser.add_argument("--batch", type=float, required=True, help="seconds of sound in a batch, padding included")
    parser.add_argument("--steps", type=int, help="stop after so many batches; the rate falls over them")
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--teach", action="store_true", help="learn to hear in noise what the start hears without it")
    parser.add_argument("--labels", type=float, default=0.0, help="with --teach: weight of the publisher's loss beside it")
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    folder = RUNS / args.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    pieces = words()
    speech = Speech(lambda text: encode(text, pieces))
    noise, batches = Noise(speech), speech.batches(args.batch, args.passes)
    steps = min(args.steps or len(batches), len(batches))
    print(len(speech.table), "sentences,", speech.left_out, "left out,", len(batches), "batches,", steps, "steps", flush=True)

    use_public_code()
    from lhotse.dataset import SpecAugment
    from optim import ScaledAdam
    from train import set_batch_count

    from icefall.utils import get_parameter_groups_with_lrs

    model, settings = load()
    start = {k: v.clone() for k, v in model.state_dict().items()}
    teacher = None
    if args.teach:
        teacher = load()[0].to(DEVICE).eval()
        teacher.requires_grad_(False)
    model.to(DEVICE).train()
    for name, module in model.named_modules():
        if hasattr(module, "name"):
            module.name = name
    set_batch_count(model, SETTLED)
    for name in FROZEN:
        getattr(model, name).requires_grad_(False)
    optimiser = ScaledAdam(get_parameter_groups_with_lrs(model, lr=args.rate, include_names=True, freeze_modules=FROZEN), lr=args.rate, clipping_scale=2.0)
    shares = [group["lr"] / args.rate for group in optimiser.param_groups]
    scaler = torch.amp.GradScaler(DEVICE.type, init_scale=1.0, enabled=DEVICE.type == "cuda")
    fbank = Fbank().to(DEVICE)
    # Stretching the time would move the frames of the two models apart, so it is left out when one learns from the other.
    augment = SpecAugment(time_warp_factor=None if args.teach else 80, num_frame_masks=10, features_mask_size=27, num_feature_masks=2, frames_mask_size=100)

    step = since = failures = in_mean = 0
    spent, heard, mean = 0.0, 0.0, {k: torch.zeros_like(v) for k, v in start.items()}
    same = {"rate": args.rate, "batch": args.batch, "steps": steps, "passes": args.passes, "teach": args.teach, "labels": args.labels}
    if (folder / "state.pt").exists() and not args.no_save:
        state = torch.load(folder / "state.pt", map_location="cpu", weights_only=False)
        assert state["same"] == same, f"this folder holds a run with other settings: {state['same']}"
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        scaler.load_state_dict(state["scaler"])
        step, since, in_mean, mean, spent, heard = (state[k] for k in ("step", "since", "in_mean", "mean", "spent", "heard"))
        print("goes on from its full state at step", step, flush=True)
        del state
    elif (folder / "carry.pt").exists() and not args.no_save:
        state = torch.load(folder / "carry.pt", map_location="cpu", weights_only=True)
        assert state["same"] == same, f"this folder holds a run with other settings: {state['same']}"
        model.load_state_dict(carry.unpack(state["change"], start))
        step, spent, heard = state["step"], state["spent"], state["heard"]
        print("goes on from the small copy at step", step, flush=True)
        del state
    log = (folder / "log.jsonl").open("a", encoding="utf-8", newline="\n")
    began, since_log = time.time(), {"loss": 0.0, "tokens": 0, "sound": 0.0, "time": time.time()}

    def keep() -> None:
        if args.no_save:
            return
        about = dict(same=same, step=step, spent=spent + time.time() - began, heard=heard)
        save(folder / "state.pt", dict(model=model.state_dict(), optimiser=optimiser.state_dict(), scaler=scaler.state_dict(),
                                       since=since, in_mean=in_mean, mean=mean, **about))
        save(folder / "carry.pt", dict(change=carry.pack(model.state_dict(), start), **about))

    def close_part(number: int) -> None:
        nonlocal in_mean, mean
        if in_mean and not args.no_save:
            save(folder / f"part-{number}.pt", {"model": mean, "samples": in_mean})
        in_mean, mean = 0, {k: torch.zeros_like(v) for k, v in start.items()}

    for number, batch in stream(speech, noise, batches, step, steps):
        value = int(np.random.default_rng([SEED, 2, number]).integers(2**31))
        random.seed(value)
        torch.manual_seed(value)
        for listener in (model, teacher) if teacher else (model,):
            listener.encoder.chunk_size, listener.encoder.left_context_frames = [(v,) for v in draw_step(random.Random(value), settings)]
        for group, share in zip(optimiser.param_groups, shares):
            group["lr"] = share * rate_at(step, steps, args.rate, since)
        sound, tokens = float(batch["samples"].sum()) / RATE, sum(map(len, batch["tokens"]))
        try:
            x, lengths = fbank(torch.from_numpy(batch["audio"]).to(DEVICE), torch.from_numpy(batch["samples"]).to(DEVICE))
            where = torch.stack([torch.arange(len(x)), torch.zeros(len(x), dtype=torch.long), lengths.cpu()], dim=1).to(torch.int32)
            x = augment(x, where)
            if teacher:
                clean, _ = fbank(torch.from_numpy(batch["clean"]).to(DEVICE), torch.from_numpy(batch["samples"]).to(DEVICE))
                loss, pruned = losses_beside_the_start(model, teacher, x, clean, lengths, batch["tokens"], args.labels)
                tokens = int(lengths.sum()) // 4  # shown as the distance for each frame
            else:
                with torch.amp.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                    loss, pruned = losses(model, x, lengths, batch["tokens"])
            if not torch.isfinite(loss):
                raise NotANumber
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
        except (torch.cuda.OutOfMemoryError, NotANumber) as error:
            failures += 1
            print(f"step {step}: batch left out ({type(error).__name__} {str(error)[:80]})", flush=True)
            loss = pruned = None
            if failures > MOST_FAILURES:
                raise
        optimiser.zero_grad(set_to_none=True)
        step, since, heard = step + 1, since + 1, heard + sound
        if loss is None:
            torch.cuda.empty_cache()
            continue
        # 16-bit numbers: keep the scale of the loss from staying low after a bad batch, as in the publisher's program
        if step % 100 == 0 and scaler.is_enabled() and scaler.get_scale() < 8:
            scaler.update(scaler.get_scale() * 2)
        since_log["loss"] += float(pruned)
        since_log["tokens"] += tokens
        since_log["sound"] += sound
        if step % MEAN_EVERY == 0:
            in_mean += 1
            for key, weight in model.state_dict().items():
                mean[key] += (weight.detach().float().cpu() - mean[key]) / in_mean
        if step % LOG_EVERY == 0:
            now = time.time()
            row = {"step": step, "of": steps, "loss_per_token": round(since_log["loss"] / max(1, since_log["tokens"]), 4),
                   "rate": round(rate_at(step, steps, args.rate, since), 7), "sound_per_second": round(since_log["sound"] / (now - since_log["time"]), 1),
                   "hours_heard": round(heard / 3600, 2), "minutes": round((spent + now - began) / 60, 1), "scale": scaler.get_scale(),
                   "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
            since_log = {"loss": 0.0, "tokens": 0, "sound": 0.0, "time": now}
        if step * PARTS // steps > (step - 1) * PARTS // steps:
            close_part(step * PARTS // steps)
        if step % args.save_every == 0:
            keep()
            since_log["time"] = time.time()
    if not args.no_save:
        keep()
        save(folder / "last.pt", {"model": {k: v.detach().float().cpu() for k, v in model.state_dict().items()}})
    print("finished after", round((spent + time.time() - began) / 60, 1), "minutes,", failures, "batches left out", flush=True)


if __name__ == "__main__":
    main()
