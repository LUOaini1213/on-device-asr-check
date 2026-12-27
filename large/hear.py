"""Let the large model listen on the graphics card, many recordings at once, in steps as when it runs live.

    python -m large.hear start tuning                     # the untouched start
    python -m large.hear trial-a tuning --weights work/v3/runs/trial-a/last.pt
    python -m large.hear mix75 tuning --weights A.pt B.pt --share 0.75   # mean of A and B, 75% of it and 25% of the start

The encoder sees a whole sentence, but every step is only allowed to look at what it would have heard by then. The texts go to
ASR_WORK/work/v3/texts/<set>/<name>.jsonl, in the form that tune.listen writes, so the same program counts the errors.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from asrcheck.mixing import RATE, read
from asrcheck.scoring import count
from asrcheck.textnorm import normalise
from large import english, sets
from large.public import START, load, words
from large.train import DEVICE
from tune import listen
from tune.features import Fbank
from tune.noises import CONDITIONS, STRONG
from tune.paths import WORK, read_json

TEXTS = WORK / "work" / "v3" / "texts"
STEP, LEFT = 24, 256  # frames of 20 ms: 480 ms, and 5.12 s of memory
TAIL = RATE  # one second of silence after the end, as in tune.listen
SETS = {"tuning": ("tuning", "test")}  # the 93 tuning sentences of the second version and its 199 test sentences


@torch.inference_mode()
def greedy(model, encoded: torch.Tensor, lengths: torch.Tensor, unknown: int) -> list[list[int]]:
    """The best next token, at most one for each frame, as sherpa-onnx does it."""
    n, said = len(encoded), [[] for _ in range(len(encoded))]
    encoded = model.joiner.encoder_proj(encoded)
    before = torch.zeros((n, 2), dtype=torch.long, device=encoded.device)
    before[:, 0] = -1  # nothing was said yet

    def decoder():
        return model.joiner.decoder_proj(model.decoder(before, need_pad=False)).squeeze(1)

    decoded = decoder()
    for t in range(encoded.shape[1]):
        best = model.joiner.output_linear(torch.tanh(encoded[:, t] + decoded)).argmax(dim=1)
        new = (best != 0) & (best != unknown) & (t < lengths)
        if bool(new.any()):
            for k in new.nonzero()[:, 0].tolist():
                said[k].append(int(best[k]))
            before = torch.where(new[:, None], torch.stack([before[:, 1], best], dim=1), before)
            decoded = decoder()
    return said


@torch.inference_mode()
def texts(model, clips: list[np.ndarray], pieces, batch_seconds: float = 600.0, step: int = STEP, left: int = LEFT, numbers: bool = False) -> list:
    """What the model writes for each recording; numbers: as the numbers of its pieces."""
    fbank = Fbank().to(DEVICE)
    model.encoder.chunk_size, model.encoder.left_context_frames = (step,), (left,)
    order, out, k = np.argsort([len(c) for c in clips]), [""] * len(clips), 0
    while k < len(order):
        size = max(1, int(batch_seconds * RATE / (len(clips[order[min(k + 1, len(order) - 1)]]) + TAIL)))
        while size > 1 and size * (len(clips[order[min(k + size, len(order)) - 1]]) + TAIL) > batch_seconds * RATE:
            size -= 1
        rows = order[k:k + size]
        samples = np.array([len(clips[i]) + TAIL for i in rows])
        audio = np.zeros((len(rows), samples.max()), dtype=np.float32)
        for j, i in enumerate(rows):
            audio[j, :len(clips[i])] = clips[i]
        x, lengths = fbank(torch.from_numpy(audio).to(DEVICE), torch.from_numpy(samples).to(DEVICE))
        with torch.amp.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            encoded, encoded_lengths = model.forward_encoder(x, lengths)
        for i, ids in zip(rows, greedy(model, encoded.float(), encoded_lengths, pieces.unk_id())):
            out[i] = ids if numbers else pieces.decode(ids)
        k += size
    return out


def recordings(name: str) -> list[tuple[str, str, Path]]:
    """All recordings of a set. The AISHELL sentences of the old test are no part of it."""
    return [r for part in SETS[name] for r in listen.recordings(part) if not (part == "test" and r[0] == "aishell")]


def references(name: str) -> dict[str, list[str]]:
    return {k: v for part in SETS[name] for k, v in listen.references(part).items()}


def mixed(paths: list[Path], share: float) -> dict:
    """The mean of the given weights, and beside it a part of the start."""
    start = torch.load(START, map_location="cpu", weights_only=True)["model"]
    given = [torch.load(p, map_location="cpu", weights_only=True)["model"] for p in paths]
    return {k: share * sum(g[k].float() for g in given) / len(given) + (1 - share) * v if given else v for k, v in start.items()}


def rates(rows: list[dict], said: dict) -> dict[str, float]:
    totals = {}
    for r in rows:
        c = count(said[r["clip"]], normalise(r["text"]))
        wrong, units = totals.get(r["condition"], (0, 0))
        totals[r["condition"]] = (wrong + c["errors"], units + c["units"])
    out = {k: w / u for k, (w, u) in totals.items()}
    for key, names in (("strong", STRONG), ("seven", CONDITIONS)):
        if all(c in out for c in names):
            out[key] = float(np.mean([out[c] for c in names]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("set", choices=(*SETS, *sets.SETS))
    parser.add_argument("--weights", nargs="*", default=[], type=Path)
    parser.add_argument("--start", type=Path, default=START, help="another file with weights and settings")
    parser.add_argument("--share", type=float, default=1.0)
    parser.add_argument("--save", type=Path, help="keep the mixed weights here")
    parser.add_argument("--part", action="store_true", help="only the recordings that are there; the result is not for a choice")
    args = parser.parse_args()
    began = time.time()
    model, _ = load(args.start)
    if args.weights:
        weights = mixed(args.weights, args.share)
        model.load_state_dict(weights)
        if args.save:
            torch.save({"model": weights}, args.save)
    model.to(DEVICE).eval()
    if args.set in sets.SETS:  # second session: the texts are counted by large.judge
        rows = sets.recordings(args.set)
        said = texts(model, [read(path).astype(np.float32) for _, _, path in rows], words())
        (TEXTS / args.set).mkdir(parents=True, exist_ok=True)
        (TEXTS / args.set / f"{args.name}.jsonl").write_text("".join(json.dumps({"condition": c, "clip": k, "text": t}, ensure_ascii=False) + "\n"
                                                             for (c, k, _), t in zip(rows, said)), encoding="utf-8")
        print(args.name, args.set, len(rows), "recordings heard in", round(time.time() - began), "s", flush=True)
        return
    rows = recordings(args.set)
    rows += [("english", r["clip"], english.AUDIO / f"{r['clip']}.wav") for r in read_json(english.LISTS / "english.json")]
    if args.part:
        rows = [r for r in rows if r[2].exists()]
        args.name += "-part"
    said = texts(model, [read(path).astype(np.float32) for _, _, path in rows], words())
    out = [{"condition": c, "clip": k, "text": t} for (c, k, _), t in zip(rows, said)]
    (TEXTS / args.set).mkdir(parents=True, exist_ok=True)
    (TEXTS / args.set / f"{args.name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    found = {k: round(100 * v, 2) for k, v in rates([r for r in out if r["condition"] != "english"], references(args.set)).items()}
    print(args.name, found, "English words", english.right_words({r["clip"]: r["text"] for r in out if r["condition"] == "english"}),
          f"{time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
