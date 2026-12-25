"""Fine-tune the published weights on one laptop graphics card, with or without noise.

    python -m tune.train clean                         # the control run
    python -m tune.train noisy                         # the same with noise
    python -m tune.train noisy --name trial-a --steps 400 --rate 0.0045   # a short trial
    python -m tune.train noisy --name timing --steps 60 --no-save         # how fast is it?

The same command goes on after an interruption: the state is saved every 200 steps. Weights go to
ASR_WORK/work/v2/runs/<name>, the log with it.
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
from atdataset import SpecAugment

from asrcheck.mixing import RATE
from tune.data import SEED, Noise, Speech, stream
from tune.features import Fbank
from tune.model import PUBLISHED, START, build, fill, weights
from tune.paths import RUNS
from zipformer.modules.optim import ScaledAdam
from zipformer.utils.utils import get_parameter_groups_with_lrs

PASSES = 8
BATCHES_PER_STEP = 2
MEMORY_SHARE = 0.75
WARM_UP = 100  # steps
END_RATE = 0.1  # of the start
SETTLED = 100000.0  # tells the model that its early training phase, with its extra dropout, is over
SAVE_EVERY, LOG_EVERY, AVERAGE_EVERY, KEEP_PASSES = 200, 25, 25, 4


def rate_at(step: int, steps: int, start: float) -> float:
    """Up over the first 100 steps, then down along half a cosine to a tenth."""
    down = END_RATE + (1 - END_RATE) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
    return start * down * min(1.0, 0.1 + 0.9 * step / WARM_UP)


def seed_all(epoch: int, number: int) -> None:
    """Dropout, masks and the listening step drawn at random are then the same in both runs, and after a restart."""
    value = int(np.random.default_rng([SEED, epoch, number, 2]).integers(2**31))
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def save(path: Path, state: dict) -> None:
    """Write beside the old file first, so that a crash never leaves half a file."""
    part = path.with_suffix(".part")
    torch.save(state, part)
    os.replace(part, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("clean", "noisy"))
    parser.add_argument("--name")
    parser.add_argument("--rate", type=float)
    parser.add_argument("--steps", type=int, help="stop after so many steps; the rate falls over them")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    folder = RUNS / "runs" / (args.name or args.kind)
    folder.mkdir(parents=True, exist_ok=True)
    rate = args.rate or json.loads((RUNS / "runs" / "rate.json").read_text())["rate"]
    torch.set_num_threads(1)
    # Clips of many lengths make PyTorch hoard memory. Past the card's 4 GB Windows swaps, and training takes twice as long.
    torch.cuda.set_per_process_memory_fraction(MEMORY_SHARE)

    speech, noise = Speech(), Noise() if args.kind == "noisy" else None
    per_pass = [len(speech.batches(e)) for e in range(PASSES)]
    steps = args.steps or sum(per_pass) // BATCHES_PER_STEP
    model = build()
    fill(model, weights(PUBLISHED[START]))
    model.cuda().train()
    for module_name, module in model.named_modules():
        if hasattr(module, "batch_count"):
            module.batch_count = SETTLED
        if hasattr(module, "name"):
            module.name = module_name
    optimiser = ScaledAdam(get_parameter_groups_with_lrs(model, lr=rate, include_names=True), lr=rate, clipping_scale=2.0)
    shares = [group["lr"] / rate for group in optimiser.param_groups]  # some parts of the model learn more slowly
    fbank = Fbank().cuda()
    augment = SpecAugment(time_warp_factor=80, num_frame_masks=10, features_mask_size=27, num_feature_masks=2,
                          frames_mask_size=100, max_frames_mask_fraction=0.15, p=0.9)

    epoch = number = batches = 0
    mean, samples_in_mean, spent = {k: v.detach().double().cpu() * 0 for k, v in model.state_dict().items()}, 0, 0.0
    latest = folder / "latest.pt"
    if latest.exists() and not args.no_save:
        state = torch.load(latest, map_location="cpu", weights_only=False)
        assert state["rate"] == rate and state["steps"] == steps, "this folder holds a run with other settings"
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        epoch, number, batches, mean, samples_in_mean, spent = (state[k] for k in ("epoch", "number", "batches", "mean", "samples_in_mean", "spent"))
        del state
        print(f"goes on at pass {epoch + 1}, batch {number}", flush=True)
    log = (folder / "log.jsonl").open("a", encoding="utf-8", newline="\n")
    began, losses, sound = time.time(), [], 0.0

    def keep(done: bool = False) -> None:
        if not args.no_save:
            save(latest, dict(model=model.state_dict(), optimiser=optimiser.state_dict(), epoch=epoch, number=number, batches=batches,
                              mean=mean, samples_in_mean=samples_in_mean, spent=spent + time.time() - began, rate=rate, steps=steps, done=done))

    while epoch < PASSES and batches // BATCHES_PER_STEP < steps:
        for number_now, batch in stream(speech, noise, epoch, number):
            number = number_now
            seed_all(epoch, number)
            audio = torch.from_numpy(batch["audio"]).cuda()
            x, lengths = fbank(audio, torch.from_numpy(batch["samples"]).cuda())
            x = augment(x, feature_lens=lengths.cpu())
            encoded, encoded_lengths = model.forward_encoder(x, lengths)
            log_probs = model.ctc_output(encoded).permute(1, 0, 2)
            loss = torch.nn.functional.ctc_loss(
                log_probs, torch.tensor([t for row in batch["tokens"] for t in row]), encoded_lengths.cpu(),
                torch.tensor([len(row) for row in batch["tokens"]]), reduction="none", zero_infinity=True)
            loss.sum().backward()
            losses.append(float(loss.detach().sum()) / sum(len(row) for row in batch["tokens"]))
            assert math.isfinite(losses[-1]), "the loss is no longer a number"
            batches, number, sound = batches + 1, number + 1, sound + float(batch["samples"].sum()) / RATE
            if batches % BATCHES_PER_STEP:
                continue
            step = batches // BATCHES_PER_STEP
            for group, share in zip(optimiser.param_groups, shares):
                group["lr"] = share * rate_at(step, steps, rate)
            optimiser.step()
            optimiser.zero_grad()
            if step % AVERAGE_EVERY == 0:
                samples_in_mean += 1
                for key, value in model.state_dict().items():
                    mean[key] += (value.detach().double().cpu() - mean[key]) / samples_in_mean
            if step % LOG_EVERY == 0:
                took = time.time() - began
                row = {"step": step, "of": steps, "pass": epoch + 1, "loss_per_token": round(float(np.mean(losses)), 4),
                       "rate": round(rate_at(step, steps, rate), 6), "sound_per_second": round(sound / took, 1),
                       "minutes": round((spent + took) / 60, 1), "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
                log.write(json.dumps(row) + "\n")
                log.flush()
                if step % (8 * LOG_EVERY) == 0 or args.steps:
                    print(row, flush=True)
                losses = []
            if step % SAVE_EVERY == 0:
                keep()
            if step >= steps:
                break
        else:
            epoch, number = epoch + 1, 0
            if not args.no_save:
                save(folder / f"pass-{epoch}.pt", {"model": {k: v.float() for k, v in mean.items()}, "samples": samples_in_mean})
                (folder / f"pass-{epoch - KEEP_PASSES}.pt").unlink(missing_ok=True)
            mean, samples_in_mean = {k: v * 0 for k, v in mean.items()}, 0
            keep(done=epoch == PASSES)
            print(f"pass {epoch} of {PASSES} finished", flush=True)
    if not args.no_save:
        final = {"model": {k: v.cpu() for k, v in model.state_dict().items()}}
        torch.save(final, folder / "last.pt")
        if not args.steps and not (folder / f"pass-{PASSES}.pt").exists():
            # The run ends on its last step, before the mean of the last pass is written. By then the rate is at a tenth and the
            # weights hardly move, so the final weights stand for the last pass (docs/design.md, section 21).
            torch.save(final, folder / f"pass-{PASSES}.pt")
    print("finished after", round((spent + time.time() - began) / 60, 1), "minutes", flush=True)


if __name__ == "__main__":
    main()
