"""The second version from download to README, in order.

    python scripts/run_v2.py --score     # only the figures, from the saved outputs: a minute, no model, no download
    python scripts/run_v2.py             # everything: 6 GB of downloads, about five hours on a small graphics card

Two environments are used, because PyTorch and the recogniser want different versions of the same packages.
Run this file with the one of requirements.txt and name the other in TRAIN_PYTHON (requirements-train.txt).
ASR_WORK names the folder for data and weights, a path without Chinese characters and with 20 GB of room.
Every step can be repeated: finished downloads, passes and recordings are not done twice.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE, TRAIN = sys.executable, os.environ.get("TRAIN_PYTHON", sys.executable)
M = Path(os.environ.get("ASR_WORK", ROOT)) / "models"
STARTS = [f"--file={n}={M / p}" for n, p in (
    ("start-2025-fp32", "small2025/model.onnx"), ("start-2026-fp32", "small2026/ctc-chunk-32-left-128.onnx"),
    ("start-2025-int8", "small2025/model.int8.onnx"), ("start-2026-int8", "small2026/ctc-chunk-32-left-128.int8.onnx"))]
STEPS = [
    (HERE, "scripts/fetch.py"), (HERE, "scripts/fetch.py", "--v2"), (TRAIN, "scripts/fetch_parts.py", "street", "points", "aishell"),
    (HERE, "-m", "tune.lists", "--check"), (TRAIN, "-m", "tune.prepare"), (HERE, "-m", "tune.noises", "prepare"),
    (HERE, "-m", "tune.noises", "mix", "tuning"), (HERE, "-m", "tune.noises", "mix", "test"), (HERE, "scripts/wind_overlap.py"),
    (HERE, "-m", "tune.listen", "tuning", *STARTS), (HERE, "-m", "tune.start_choice"), (TRAIN, "-m", "tune.recover"), (TRAIN, "-m", "tune.check_start"),
    *((TRAIN, "-m", "tune.train", "noisy", "--name", f"trial-{r}", "--rate", r, "--steps", "400") for r in ("0.0045", "0.0015", "0.0005")),
    (TRAIN, "-m", "tune.choose", "rate"),
    (TRAIN, "-m", "tune.train", "clean"), (TRAIN, "-m", "tune.train", "noisy"),
    (TRAIN, "-m", "tune.choose", "passes", "clean"), (TRAIN, "-m", "tune.choose", "passes", "noisy"),
    (TRAIN, "-m", "tune.choose", "run"), (TRAIN, "-m", "tune.choose", "files"),
    (HERE, "-m", "tune.denoise", "clean", "tuning", "gtcrn", "dpdfnet2"), (HERE, "-m", "tune.denoise", "listen", "tuning", "trained-int8"),
    (HERE, "-m", "tune.denoise", "choose", "trained-int8"),
    (HERE, "-m", "tune.listen", "test", "all"), (HERE, "-m", "tune.denoise", "clean", "test"), (HERE, "-m", "tune.denoise", "listen", "test", "trained-int8"),
    (HERE, "-m", "tune.speed"), (HERE, "tools/build_live.py"), (HERE, "tools/build_live.py", "--models")]

for step in ([] if "--score" in sys.argv else STEPS) + [(HERE, "-m", "tune.score"), (HERE, "tools/build_live.py", "--text")]:
    print("==", " ".join(step[1:]), flush=True)
    subprocess.run([str(part) for part in step], cwd=ROOT, check=True, env=dict(os.environ, LISTEN_PYTHON=HERE))
