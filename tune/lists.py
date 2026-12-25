"""Draw every list of the second version with fixed seeds, and prove that no sentence is in two of them.

    python -m tune.lists            # draws the lists and writes results/v2/lists
    python -m tune.lists --check    # checks the committed lists again, needs no audio

The first version has already used 100 test, 30 threshold and 8 pilot sentences. None of them is used here to
tune or to test anything.
"""
import json
import re
import sys
import tarfile

import numpy as np

from asrcheck.sampling import CLIPS, ROOT, eligible, read_table
from asrcheck.textnorm import HAN, spoken
from tune.paths import DATA, LISTS, read_json, write_json

SEED = 20261230
MAX_TRAIN_SECONDS = 20.0
HELD_OUT_READERS = 2  # of the 22 AISHELL readers, kept for a look at forgetting while tuning
HELD_OUT_SENTENCES = 100
FORGETTING = 500


def draw_one_each(rows: dict, used: set, name: str, seed: int) -> list[dict]:
    """One recording of every sentence that is still unused."""
    rng = np.random.default_rng(seed)
    numbers = rng.permutation(sorted((n for n in rows if n not in used), key=int))
    out = []
    for k, number in enumerate(numbers):
        choices = rows[str(number)]
        out.append({"clip": f"{name}-{k:03d}", **choices[rng.integers(len(choices))]})
    return out


def label(text: str) -> str | None:
    """The sentence as it is said, characters only, as a training label. None when it cannot be written safely."""
    if re.search("[A-Za-z°℃$€£+=×²³/~]", text):  # the vocabulary has no Latin letters, and signs are read in many ways
        return None
    if re.search(r"公元前?\s*\d", text):  # 公元 1100 年 is read as a number or digit by digit
        return None
    if re.search(r"(?<![\d.])2(?![\d.%])(?!\s*(?:月|日|号|年))", text):  # "2 人" is said 两 or 二; the text does not say which
        return None
    said = re.sub("(?<![十百千万零一二三四五六七八九])二(?=[千万亿])", "两", spoken(text))
    if re.search(r"[A-Za-z0-9]", said):
        return None
    return "".join(re.findall(f"[{HAN}〇]", said)) or None


def fleurs_training(rows: dict) -> list[dict]:
    out = []
    for number in sorted(rows, key=int):
        for row in rows[number]:
            text = label(row["reference"])
            if text and row["seconds"] <= MAX_TRAIN_SECONDS:
                out.append({"file": row["file"], "sentence": number, "text": text, "seconds": row["seconds"]})
    return out


def aishell_transcripts() -> dict[str, str]:
    lines = (DATA / "aishell" / "aishell_transcript_v0.8.txt").read_text(encoding="utf-8").splitlines()
    return {name: text.replace(" ", "") for name, text in (line.split(maxsplit=1) for line in lines)}


def aishell_training() -> tuple[list[dict], list[dict]]:
    """20 of the 22 readers for training, 2 for tuning."""
    readers = sorted(p.name[:5] for p in (DATA / "aishell" / "train").glob("S*.tar.gz"))
    held_out = sorted(np.random.default_rng(SEED + 2).permutation(readers)[:HELD_OUT_READERS])
    said, train, spare = aishell_transcripts(), [], []
    for reader in readers:
        with tarfile.open(DATA / "aishell" / "train" / f"{reader}.tar.gz", "r|gz") as tar:
            for member in tar:
                name = member.name.rsplit("/", 1)[-1][:-4]
                if member.name.endswith(".wav") and name in said and re.fullmatch(f"[{HAN}]+", said[name]):
                    row = {"file": name, "reader": reader, "text": said[name],
                           "seconds": round((member.size - 44) / 32000, 2)}
                    (spare if reader in held_out else train).append(row)
    spare.sort(key=lambda r: r["file"])
    picks = np.random.default_rng(SEED + 3).permutation(len(spare))[:HELD_OUT_SENTENCES]
    return sorted(train, key=lambda r: r["file"]), [{"clip": f"hold-{k:03d}", **spare[i]} for k, i in enumerate(picks)]


def check() -> dict:
    first = json.loads(CLIPS.read_text(encoding="utf-8"))
    test, tuning = read_json(LISTS / "test.json"), read_json(LISTS / "tuning.json")
    train = read_json(LISTS / "train_fleurs.json")
    hold, aishell_train = read_json(LISTS / "tuning_aishell.json"), read_json(LISTS / "train_aishell.json")
    forget = read_json(LISTS / "aishell_test.json")
    assert len(test) == 199 and len(tuning) == 93 and len(forget) == FORGETTING
    for key in ("file", "sentence", "reference"):
        values = [c[key] for c in first + test + tuning]
        assert len(values) == len(set(values)), f"the same {key} is used twice"
    known = {"".join(re.findall(f"[{HAN}]", spoken(c["reference"]))) for c in first + test + tuning}
    assert not known & {r["text"] for r in train}, "a training sentence is also in a test or tuning list"
    assert not {r["file"] for r in train} & {c["file"] for c in first + test + tuning}
    readers = {r["reader"] for r in aishell_train}
    assert not readers & {r["reader"] for r in hold} and not readers & {c["speaker"] for c in forget}
    said = {r["text"] for r in aishell_train} | {r["text"] for r in hold}
    # Many AISHELL readers read the same news sentences; that is counted, not hidden.
    return {"test": len(test), "tuning": len(tuning), "training": len(train) + len(aishell_train),
            "aishell_test": len(forget), "aishell_test_also_read_in_training":
            sum(c["reference"].replace(" ", "") in said for c in forget)}


def main() -> None:
    if "--check" not in sys.argv:
        first = json.loads(CLIPS.read_text(encoding="utf-8"))
        used = {c["split"] == "test": set() for c in first}
        for c in first:
            used[c["split"] == "test"].add(c["sentence"])
        old = ROOT / "data" / "fleurs"
        write_json(LISTS / "test.json", draw_one_each(eligible(read_table(old / "test.tsv")), used[True], "new", SEED))
        write_json(LISTS / "tuning.json", draw_one_each(eligible(read_table(old / "dev.tsv")), used[False], "tune", SEED + 1))
        write_json(LISTS / "train_fleurs.json", fleurs_training(read_table(DATA / "fleurs" / "train.tsv")), indent=0)
        train, hold = aishell_training()
        write_json(LISTS / "train_aishell.json", train, indent=0)
        write_json(LISTS / "tuning_aishell.json", hold)
        for name, rows in (("test", read_json(LISTS / "test.json")), ("tuning", read_json(LISTS / "tuning.json")),
                           ("FLEURS training", read_json(LISTS / "train_fleurs.json")), ("AISHELL training", train)):
            print(name, len(rows), "recordings,", round(sum(r["seconds"] for r in rows) / 3600, 2), "h")
    if (LISTS / "aishell_test.json").exists():
        print("no overlap;", check())


if __name__ == "__main__":
    main()
