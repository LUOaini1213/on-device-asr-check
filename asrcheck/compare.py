"""Hold new outputs of the models against the saved ones.

    python -m asrcheck.compare work/fresh     # writes results/rerun.json

Whatever is in the folder is compared, so this also works while the models are still running.
"""
import json
import sys
from pathlib import Path

from asrcheck.recognise import rows_of
from asrcheck.sampling import ROOT


def compare(saved: list[dict], new: list[dict]) -> dict:
    old = {(r["condition"], r["clip"]): r for r in saved}
    pairs = [(old[r["condition"], r["clip"]], r) for r in new]
    return {"compared": len(pairs), "of": len(old), "same_text": sum(a["text"] == b["text"] for a, b in pairs),
            "largest_confidence_difference": round(max(abs(a["confidence"] - b["confidence"]) for a, b in pairs), 4)}


def main(folder: Path) -> None:
    found = {f.stem: compare(rows_of(f.stem), rows_of(f.stem, folder)) for f in sorted(folder.glob("*.jsonl"))}
    assert found, f"no outputs in {folder}"
    for model, r in found.items():
        print(f"{model}: {r['same_text']} of {r['compared']} texts the same as saved ({r['of']} saved)")
    (ROOT / "results" / "rerun.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
