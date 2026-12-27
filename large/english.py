"""Keep the English of the model: sentences with English words for the training, and others to count what is left of it.

    python -m large.english lists     # FLEURS Mandarin sentences with English words: training part, and development and test part
    python -m large.english sounds    # their recordings, from the FLEURS archives
    python -m large.english labels    # what the untouched start writes for the training ones becomes their label

FLEURS cannot say whether a reader read "(Moldova)" in brackets aloud. So the label is not the written sentence but what the start hears without
noise. The count looks at English words that are in the written sentence and in the text of the model.
"""
import io
import json
import re
import sys
import tarfile

import numpy as np
from scipy.io import wavfile

from asrcheck.mixing import RATE
from asrcheck.sampling import CLIPS, ROOT, read_table
from asrcheck.textnorm import normalise
from tune import noises
from tune.paths import DATA, WORK, read_json, write_json

LISTS = ROOT / "results" / "v3" / "lists"
AUDIO = WORK / "work" / "v3" / "audio" / "english"
SECONDS = 20.0
WORD = re.compile("[a-z]{2,}")


def with_english(path) -> list[dict]:
    rows = [r for group in read_table(path).values() for r in group]
    return sorted((r for r in rows if re.search("[A-Za-z]{2,}", r["reference"]) and r["seconds"] <= SECONDS), key=lambda r: r["file"])


def lists() -> None:
    """The first version's 100 test sentences stay out, as in all later choices."""
    first = {c["reference"] for c in json.loads(CLIPS.read_text(encoding="utf-8"))}
    out = []
    for part in ("dev", "test"):
        out += [{"part": part, **r} for r in with_english(ROOT / "data" / "fleurs" / f"{part}.tsv") if r["reference"] not in first]
    write_json(LISTS / "english.json", [{"clip": f"english-{k:03d}", "part": r["part"], "file": r["file"], "reference": r["reference"],
                                         "seconds": r["seconds"]} for k, r in enumerate(out)], indent=0)
    train = with_english(DATA / "fleurs" / "train.tsv")
    assert not {r["reference"] for r in train} & {r["reference"] for r in out}
    write_json(LISTS / "english_train.json", [{"file": r["file"], "reference": r["reference"], "seconds": r["seconds"]} for r in train], indent=0)
    print("to count:", len(out), "recordings of", len({r["reference"] for r in out}), "sentences; for training:", len(train), "of",
          len({r["reference"] for r in train}))


def members(path, wanted: set):
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            name = member.name.rsplit("/", 1)[-1]
            if name in wanted:
                rate, data = wavfile.read(io.BytesIO(tar.extractfile(member).read()))
                yield name, np.round(np.clip(noises.as_float(data, rate), -1, 1) * 32767).astype(np.int16)


def sounds() -> None:
    AUDIO.mkdir(parents=True, exist_ok=True)
    for part in ("dev", "test"):
        if not (ROOT / "data" / "fleurs" / f"{part}.tar.gz").exists():
            print("no", part, "archive here, its sentences are left out")
            continue
        wanted = {r["file"]: r["clip"] for r in read_json(LISTS / "english.json") if r["part"] == part}
        for name, data in members(ROOT / "data" / "fleurs" / f"{part}.tar.gz", set(wanted)):
            wavfile.write(AUDIO / f"{wanted[name]}.wav", RATE, data)
    folder, place, table = DATA / "speech", 0, []
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "english.pcm").open("wb") as out:
        for name, data in members(DATA / "fleurs" / "train.tar.gz", {r["file"] for r in read_json(LISTS / "english_train.json")}):
            out.write(data.tobytes())
            table.append({"corpus": "english", "name": name, "start": place, "length": len(data)})
            place += len(data)
    write_json(folder / "english_all.json", table, indent=None)
    print(len(list(AUDIO.glob("*.wav"))), "to count,", len(table), "for training")


def labels() -> None:
    """The start's own text, as the numbers of its pieces. Recordings for which it writes no English word are left out."""
    from large.hear import texts
    from large.public import START, load, words
    from large.train import DEVICE

    folder, pieces = DATA / "speech", words()
    table, samples = read_json(folder / "english_all.json"), np.fromfile(folder / "english.pcm", dtype=np.int16)
    model, _ = load(START)
    clips = [samples[r["start"]:r["start"] + r["length"]].astype(np.float32) / 32768 for r in table]
    ids = texts(model.to(DEVICE).eval(), clips, pieces, numbers=True)
    kept = [{**r, "tokens": i, "text": pieces.decode(i)} for r, i in zip(table, ids) if WORD.search(pieces.decode(i).lower())]
    write_json(folder / "english.json", kept, indent=None)
    print(len(kept), "of", len(table), "recordings with English in the start's text,", round(sum(r["length"] for r in kept) / RATE / 3600, 2), "h")
    print([r["text"] for r in kept[:6]])


def english_words(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for unit in normalise(text):
        if WORD.fullmatch(unit):
            out[unit] = out.get(unit, 0) + 1
    return out


def right_words(said: dict[str, str], clips: set | None = None) -> dict[str, int]:
    """said: text for each clip. English words written, and those among them that are in the sentence. clips: only these."""
    written = right = 0
    for row in read_json(LISTS / "english.json"):
        if clips is not None and row["clip"] not in clips:
            continue
        have, want = english_words(said[row["clip"]]), english_words(row["reference"])
        written += sum(have.values())
        right += sum(min(n, want.get(w, 0)) for w, n in have.items())
    return {"written": written, "right": right}


if __name__ == "__main__":
    {"lists": lists, "sounds": sounds, "labels": labels}[sys.argv[1]]()
