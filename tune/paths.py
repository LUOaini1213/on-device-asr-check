"""Where the second version keeps its files.

Data, weights and checkpoints are large and are never committed. They go to the folder named in the
environment variable ASR_WORK, or into this repository's own ignored folders when it is not set. Some
tools cannot open paths with Chinese characters in them, so ASR_WORK should be plain ASCII.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("ASR_WORK", ROOT))
DATA = WORK / "data"
MODELS = WORK / "models"
RUNS = WORK / "work" / "v2"
RESULTS = ROOT / "results" / "v2"
LISTS = RESULTS / "lists"


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value, indent=1) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8", newline="\n")
