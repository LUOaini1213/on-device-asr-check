"""Is the start loaded rightly, and is it the published model? The rule is in docs/design.md, section 23.

    python -m large.start_check weights      # numbers that the published 8-bit file keeps in 32 bits against the state
    python -m large.start_check texts        # what PyTorch, our export and the published file write for 50 development sentences

Results go to results/v3/start_check.json.
"""
import json
import sys

import numpy as np

from asrcheck.mixing import read
from asrcheck.sampling import ROOT
from asrcheck.scoring import count
from asrcheck.textnorm import normalise
from tune import listen
from tune.paths import LISTS, MODELS, read_json, write_json

RESULT = ROOT / "results" / "v3" / "start_check.json"
STATES = {"start": "start.pt"}
SENTENCES = 50
CONDITIONS = ("quiet",)


def note(key: str, value) -> None:
    write_json(RESULT, {**(read_json(RESULT) if RESULT.exists() else {}), key: value})
    print(key, value, flush=True)


def published() -> dict[str, np.ndarray]:
    """All 32-bit tables of the published files, by their name there."""
    import onnx
    from onnx import numpy_helper

    out = {}
    for part in ("encoder.int8", "decoder"):
        for t in onnx.load(str(listen.XASR / f"{part}.onnx")).graph.initializer:
            if t.data_type == onnx.TensorProto.FLOAT and np.prod(t.dims) > 8:
                out[f"{part}:{t.name}"] = numpy_helper.to_array(t)
    return out


def weights() -> None:
    import torch

    theirs, out = published(), {}
    for label, name in STATES.items():
        path = MODELS / "xasr" / name
        ours = {k: v.numpy() for k, v in torch.load(path, map_location="cpu", weights_only=True)["model"].items()}
        by_shape: dict = {}
        for v in ours.values():
            by_shape.setdefault(v.shape, []).append(v)
        same, near, compared, distances = 0, 0, 0, []
        for value in theirs.values():
            choices = by_shape.get(value.shape, []) + [v.T for v in by_shape.get(value.shape[::-1], []) if v.ndim == 2 and value.shape != value.shape[::-1]]
            if not choices:
                continue
            compared += 1
            distance = min(float(np.linalg.norm(value - v) / (np.linalg.norm(value) + 1e-12)) for v in choices)
            same += distance < 1e-6
            near += distance < 0.1
            distances.append(distance)
        out[label] = {"tables compared": compared, "identical": same, "within 10%": near, "median distance": round(float(np.median(distances)), 4)}
    note("weights", out)


def chosen() -> list[dict]:
    """The first 50 sentences of the old test list."""
    return read_json(LISTS / "test.json")[:SENTENCES]


def compare(first: dict, second: dict) -> dict:
    """How many texts are the same, and what share of the characters differs."""
    pairs = [(normalise(first[k]), normalise(second[k])) for k in first]
    wrong = sum(count(a, b)["errors"] for a, b in pairs)
    return {"same": sum(a == b for a, b in pairs), "of": len(pairs), "characters that differ": round(wrong / max(1, sum(len(a) for a, _ in pairs)), 5)}


def texts() -> None:
    from large.export import OWN
    from large.hear import texts as hear
    from large.public import START, load, words
    from large.train import DEVICE

    clips = [c["clip"] for c in chosen()]
    sounds = {k: read(listen.AUDIO / "test" / "quiet" / f"{k}.wav") for k in clips}
    kept = [json.loads(line) for line in (RESULT.parent / "texts" / "published.jsonl").read_text(encoding="utf-8").splitlines()]
    out = {"published 8-bit": {r["clip"]: r["text"] for r in kept if r["condition"] == "quiet" and r["clip"] in sounds}}  # one thread, as here
    for name, folder in {"our export, 8-bit": OWN / "start-int8", "our export, 32-bit": OWN / "start-fp32"}.items():
        engine = listen.load("transducer", folder)
        out[name] = {k: engine.transcribe(sounds[k])["text"] for k in clips}
        print(name, "has listened", flush=True)
    model, _ = load(START)
    out["PyTorch"] = dict(zip(clips, hear(model.to(DEVICE).eval(), [sounds[k].astype(np.float32) for k in clips], words())))
    said = listen.references("test")
    errors = {n: round(sum(count(said[k], normalise(t[k]))["errors"] for k in clips) / sum(len(said[k]) for k in clips), 5) for n, t in out.items()}
    result = {"wrong characters": errors, "PyTorch and our 32-bit export": compare(out["PyTorch"], out["our export, 32-bit"]),
              "our 32-bit and 8-bit export": compare(out["our export, 32-bit"], out["our export, 8-bit"]),
              "our 8-bit export and the published file": compare(out["our export, 8-bit"], out["published 8-bit"])}
    note("texts", {**result, "loaded rightly": result["PyTorch and our 32-bit export"]["characters that differ"] <= 0.01,
                   "is the published model": result["our 8-bit export and the published file"]["same"] >= 45})
    write_json(RESULT.with_name("start_texts.json"), out)


if __name__ == "__main__":
    {"weights": weights, "texts": texts}[sys.argv[1]]()
