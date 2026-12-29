"""Write weights as ONNX files with the publisher's own export program, 480 ms steps, in 32 and in 8 bits.

    python -m large.export start                                   # the untouched start
    python -m large.export trained --weights work/v3/runs/final.pt

Two folders in the form that tune.listen reads: ASR_WORK/models/own/v3/<name>-fp32 and <name>-int8. The decoder stays in 32 bits, as in the
published file.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from large.public import CODE, ICEFALL, SHAPE, START, TOKENS
from tune.paths import MODELS

OWN = MODELS / "own" / "v3"
STEP, LEFT = 24, 256


def export(name: str, weights: Path | None, base: Path = START, step: int = STEP, left: int = LEFT) -> None:
    state = torch.load(base, map_location="cpu", weights_only=True)
    model = torch.load(weights, map_location="cpu", weights_only=True)["model"] if weights else state["model"]
    with tempfile.TemporaryDirectory() as folder:
        torch.save({"model": model}, Path(folder) / "epoch-99.pt")
        shape = [x for key in SHAPE for x in (f"--{key.replace('_', '-')}", str(state["settings"][key]))]
        subprocess.run([sys.executable, "-W", "ignore", str(CODE / "export-onnx-streaming.py"), "--tokens", str(TOKENS), "--use-averaged-model", "0",
                        "--epoch", "99", "--avg", "1", "--exp-dir", folder, "--use-transducer", "1", "--use-ctc", "0", "--chunk-size", str(step),
                        "--left-context-frames", str(left), "--context-size", str(state["settings"]["context_size"]), *shape],
                       check=True, env={**os.environ, "PYTHONPATH": f"{CODE}{os.pathsep}{ICEFALL}", "CUDA_VISIBLE_DEVICES": ""})
        for kind in ("fp32", "int8"):
            out = OWN / f"{name}-{kind}"
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            for part in ("encoder", "decoder", "joiner"):
                small = kind == "int8" and part != "decoder"
                found = [p for p in Path(folder).glob(f"{part}-*.onnx") if p.name.endswith(".int8.onnx") == small]
                assert len(found) == 1, found
                shutil.copy(found[0], out / f"{part}{'.int8' if small else ''}.onnx")
            shutil.copy(TOKENS, out / "tokens.txt")
            print(out.name, sum(p.stat().st_size for p in out.glob("*.onnx")), "bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--base", type=Path, default=START)
    args = parser.parse_args()
    export(args.name, args.weights, args.base)
