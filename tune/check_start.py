"""Do the PyTorch weights write the same text as the published file? If not, there is no training.

    python -m tune.check_start                       # results/v2/start_check.json; stops with an error if it fails
    python -m tune.check_start model.pt OTHER.json   # the same for other weights

Three things are compared on every quiet and every strong-street recording of the tuning set (design, section 13):
the published ONNX file inside sherpa-onnx, the same file fed with our own features, and the PyTorch weights fed
with our own features. A fourth line runs the path used in training, whole sentences with a mask instead of steps.
"""
import sys

import numpy as np
import onnxruntime
import torch

from asrcheck.mixing import read
from asrcheck.scoring import count
from asrcheck.textnorm import normalise
from tune.features import RATE, Fbank
from tune.listen import TAIL, references, rows_of
from tune.model import LEFT, ONNX, PUBLISHED, START, load, streaming
from tune.noises import AUDIO
from tune.paths import LISTS, RESULTS, read_json, write_json
from tune.tokens import decode

CHUNK = 32
SHERPA = "start-2026-fp32"  # its outputs come from tune.listen


def greedy(log_probs: np.ndarray) -> str:
    best = log_probs.argmax(axis=-1)
    kept = best[np.r_[True, best[1:] != best[:-1]]]
    return decode(kept[kept != 0].tolist())


def features(path) -> torch.Tensor:
    sound = np.concatenate([read(path), np.zeros(TAIL)]).astype(np.float32)
    return Fbank()(torch.from_numpy(sound)[None], torch.tensor([len(sound)]))[0][0]


class OnnxSteps:
    """The published file run step by step with ONNX Runtime alone."""

    def __init__(self, path, first_states: list[torch.Tensor]):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.names = [i.name for i in self.session.get_inputs()]
        self.first = [s.numpy() for s in first_states]

    def run(self, steps):
        states, out = self.first, []
        for step in steps:
            reply = self.session.run(None, dict(zip(self.names, [step[None].numpy(), *states])))
            out.append(reply[0][0])
            states = reply[1:]
        return np.concatenate(out)


@torch.no_grad()
def torch_steps(model, steps) -> np.ndarray:
    states, out = model.get_init_states(), []
    for step in steps:
        log_probs, states = model(step[None], states)
        out.append(log_probs[0].numpy())
    return np.concatenate(out)


def main(source=None, result=RESULTS / "start_check.json") -> None:
    torch.set_num_threads(2)
    # The streaming class replaces a method of the encoder class when it is exported, not here, so both can be used.
    model = streaming(PUBLISHED[START] if source is None else source, CHUNK)
    whole = load(PUBLISHED[START] if source is None else source, chunk=str(CHUNK), left=str(LEFT[START][CHUNK]))
    onnx = OnnxSteps(ONNX[START], model.get_init_states())
    window, hop = 2 * CHUNK + model.pad_length, 2 * CHUNK
    sherpa = {(r["condition"], r["clip"]): r["text"] for r in rows_of(SHERPA, "tuning")}
    said = references("tuning")
    rows, largest, errors = [], 0.0, {"steps": 0, "whole": 0, "units": 0}
    for condition in ("quiet", "street_strong"):
        for clip in (c["clip"] for c in read_json(LISTS / "tuning.json")):
            x = features(AUDIO / "tuning" / condition / f"{clip}.wav")
            steps = [x[i:i + window] for i in range(0, len(x) - window + 1, hop)]
            a, b = torch_steps(model, steps), onnx.run(steps)
            largest = max(largest, float(np.abs(np.exp(a) - np.exp(b)).max()))
            with torch.no_grad():
                encoded, _ = whole.forward_encoder(x[None], torch.tensor([len(x)]))
                full = greedy(whole.ctc_output(encoded)[0].numpy())
            texts = greedy(a), greedy(b), sherpa[condition, clip]
            errors["steps"] += count(said[clip], normalise(texts[0]))["errors"]
            errors["whole"] += count(said[clip], normalise(full))["errors"]
            errors["units"] += len(said[clip])
            rows.append({"condition": condition, "clip": clip, "torch_is_onnx": texts[0] == texts[1],
                         "ours_is_sherpa": normalise(texts[1]) == normalise(texts[2]), "seconds": round(len(x) / 100 - TAIL / RATE, 1)})
    n = len(rows)
    out = {"recordings": n, "torch_equals_onnx": sum(r["torch_is_onnx"] for r in rows),
           "ours_equals_sherpa": sum(r["ours_is_sherpa"] for r in rows),
           "largest_difference_of_a_probability": largest,
           "error_rate_step_by_step": errors["steps"] / errors["units"], "error_rate_training_path": errors["whole"] / errors["units"],
           "different": [r for r in rows if not (r["torch_is_onnx"] and r["ours_is_sherpa"])]}
    out["passed"] = out["torch_equals_onnx"] == n and out["ours_equals_sherpa"] >= 0.99 * n
    write_json(result, out)
    print(out)
    sys.exit(0 if out["passed"] else "The weights do not match the published file. No training.")


if __name__ == "__main__":
    main(*sys.argv[1:3])
