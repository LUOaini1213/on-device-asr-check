"""Draw the recordings with a fixed seed and prove the two sets do not overlap.

    python -m asrcheck.sampling          # writes results/clips.json and work/audio/quiet/*.wav
    python -m asrcheck.sampling --check  # re-checks the committed list, needs no audio
"""
import hashlib
import json
import re
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "results" / "clips.json"
AUDIO = ROOT / "work" / "audio"
SEED = 20261225
SIZES = {"test": 100, "threshold": 30, "pilot": 8}
MAX_SECONDS = 30.0  # Whisper listens to 30 seconds at a time
BRACKETED_LATIN = re.compile(r"[(（\[][^)）\]]*[A-Za-z][^)）\]]*[)）\]]")


def read_table(path: Path) -> dict[str, list[dict]]:
    """FLEURS table: sentence number, file, text as written, ..., samples, gender."""
    sentences: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cell = line.split("\t")
        sentences.setdefault(cell[0], []).append(
            {"sentence": cell[0], "file": cell[1], "reference": cell[2],
             "seconds": round(int(cell[5]) / 16000, 2), "reader": cell[6].lower()})
    return sentences


def eligible(sentences: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Leave out sentences with a Latin name in brackets: the text cannot say if it was read aloud."""
    kept = {}
    for number, rows in sentences.items():
        rows = [r for r in rows if r["seconds"] <= MAX_SECONDS and not BRACKETED_LATIN.search(r["reference"])]
        if rows:
            kept[number] = sorted(rows, key=lambda r: r["file"])
    return kept


def draw(test_rows: dict, validation_rows: dict, seed: int = SEED) -> list[dict]:
    """One recording per sentence, so no sentence counts twice."""
    rng = np.random.default_rng(seed)
    chosen = []
    for source, splits in ((test_rows, ("test",)), (validation_rows, ("threshold", "pilot"))):
        numbers = rng.permutation(sorted(source, key=int))
        start = 0
        for split in splits:
            for k, number in enumerate(numbers[start:start + SIZES[split]]):
                rows = source[str(number)]
                row = rows[rng.integers(len(rows))]
                chosen.append({"clip": f"{split}-{k:03d}", "split": split, **row})
            start += SIZES[split]
    return chosen


def check(clips: list[dict]) -> None:
    """Stop if a recording, a sentence or its text appears in more than one set, or twice in one."""
    for split, size in SIZES.items():
        assert sum(c["split"] == split for c in clips) == size, f"{split} should hold {size} clips"
    for key in ("clip", "file", "sentence", "reference", "sha256"):
        values = [c[key] for c in clips if key in c]
        assert len(values) == len(set(values)), f"the same {key} is used twice"
    assert all(c["seconds"] <= MAX_SECONDS for c in clips)


def main() -> None:
    if "--check" in sys.argv:
        check(json.loads(CLIPS.read_text(encoding="utf-8")))
        print("no overlap between the 100 test, 30 threshold and 8 pilot recordings")
        return
    tables = ROOT / "data" / "fleurs"
    clips = draw(eligible(read_table(tables / "test.tsv")), eligible(read_table(tables / "dev.tsv")))
    folder = AUDIO / "quiet"
    folder.mkdir(parents=True, exist_ok=True)
    for archive in ("dev", "test"):
        wanted = {c["file"]: c for c in clips if (c["split"] == "test") == (archive == "test")}
        with tarfile.open(tables / f"{archive}.tar.gz", "r|gz") as tar:
            for member in tar:
                clip = wanted.get(member.name.rsplit("/", 1)[-1])
                if clip:
                    data = tar.extractfile(member).read()
                    clip["sha256"] = hashlib.sha256(data).hexdigest()
                    (folder / f"{clip['clip']}.wav").write_bytes(data)
    assert all("sha256" in c for c in clips), "some recordings were not in the archives"
    check(clips)
    CLIPS.parent.mkdir(exist_ok=True)
    CLIPS.write_text(json.dumps(clips, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(clips)} recordings, {sum(c['seconds'] for c in clips):.0f} s")


if __name__ == "__main__":
    main()
