"""Draw the new test and the training list of the third version, and put the training speech into one long file.

    python -m large.prepare test        # 250 sentences of THCHS-30: list and sound files; run first, training must not contain them
    python -m large.prepare speech      # FLEURS, AISHELL-1, AISHELL-3: every sentence once
    python -m large.prepare trim 140    # keep 140 hours, drawn at random, FLEURS whole
    python -m large.prepare noise       # places and phone wind as in the second version, and the generated wind
    python -m large.prepare tuning      # the 100 AISHELL sentences of the tuning set

The archives are expected in ASR_WORK/data: thchs30/data_thchs30.tgz, aishell/data_aishell.tgz, aishell3/data_aishell3.tgz, fleurs/train.tar.gz.
"""
import hashlib
import io
import json
import re
import sys
import tarfile
import zipfile

import numpy as np
from scipy.io import wavfile

from asrcheck.mixing import RATE
from asrcheck.sampling import CLIPS, ROOT
from asrcheck.textnorm import HAN, normalise
from tune import lists as second
from tune import noises
from tune.paths import DATA, read_json, write_json

SEED = 20270602
RESULTS = ROOT / "results" / "v3"
LISTS = RESULTS / "lists"
SECONDS = (1.0, 20.0)
LAST_TRAINING_READER = 723  # AISHELL-1: S0002 to S0723 train, S0724 to S0763 development, S0764 to S0916 test
READERS, SENTENCES = 10, 250


def plain(text: str) -> str:
    """The sentence as the scoring sees it: two sentences count as the same if this is the same."""
    return "".join(normalise(text))


def new_test() -> None:
    """One reader for each of the 250 sentences, 25 sentences for each reader."""
    path, found = DATA / "thchs30" / "data_thchs30.tgz", {}
    with tarfile.open(path, "r|gz") as tar:
        inside = [m.name for m in tar]
    test = {n.rsplit("/", 1)[-1].removesuffix(".trn").removesuffix(".wav") for n in inside if "/test/" in n and ".wav" in n}
    for name in test:
        reader, number = name.split("_")
        found.setdefault(int(number), []).append(reader)
    readers = sorted({r for v in found.values() for r in v})
    assert len(readers) == READERS and len(found) == SENTENCES, (len(readers), len(found))
    rng = np.random.default_rng(SEED)
    places = {r: SENTENCES // READERS for r in readers}
    picked = {}
    for number in rng.permutation(sorted(found)):
        choices = [r for r in found[number] if places[r]]
        most = max(places[r] for r in choices)
        reader = str(rng.choice(sorted(r for r in choices if places[r] == most)))
        places[reader] -= 1
        picked[f"{reader}_{number}"] = (reader, int(number))
    assert not any(places.values())
    texts, sounds = {}, {}
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            name = member.name.rsplit("/", 1)[-1]
            key = name.removesuffix(".trn").removesuffix(".wav")
            if "/data/" in member.name and member.isfile() and key in picked:
                data = tar.extractfile(member).read()
                if name.endswith(".trn"):
                    texts[key] = data.decode("utf-8").splitlines()[0].replace(" ", "")
                else:
                    rate, sound = wavfile.read(io.BytesIO(data))
                    assert rate == RATE and sound.ndim == 1 and sound.dtype == np.int16
                    sounds[key] = sound
    folder, rows = DATA / "thchs30" / "test", []
    folder.mkdir(parents=True, exist_ok=True)
    for k, key in enumerate(sorted(picked, key=lambda n: picked[n][1])):
        wavfile.write(folder / f"thchs-{k:03d}.wav", RATE, sounds[key])
        rows.append({"clip": f"thchs-{k:03d}", "file": key, "reader": picked[key][0], "sentence": picked[key][1], "reference": texts[key],
                     "seconds": round(len(sounds[key]) / RATE, 2), "sha256": hashlib.sha256(sounds[key].tobytes()).hexdigest()[:16]})
    assert len({plain(r["reference"]) for r in rows}) == SENTENCES, "a sentence is there twice"
    write_json(LISTS / "test.json", rows)
    print(len(rows), "sentences,", round(sum(r["seconds"] for r in rows) / 60, 1), "min,", len({r["reader"] for r in rows}), "readers")


def kept_out() -> set[str]:
    """Every sentence of every tuning or test list, in all three versions."""
    out = {plain(c["reference"]) for c in json.loads(CLIPS.read_text(encoding="utf-8"))}
    for name in ("tuning", "test", "tuning_aishell", "aishell_test"):
        out |= {plain(c.get("reference") or c["text"]) for c in read_json(second.LISTS / f"{name}.json")}
    return out | {plain(c["reference"]) for c in read_json(LISTS / "test.json")}


class Writer:
    """Appends recordings to one file and refuses a sentence that was already used or is kept out."""

    def __init__(self):
        from large.public import encode, words

        self.encode = encode
        self.used, self.table, self.place, self.why = kept_out(), [], 0, {}
        self.pieces = words()
        (DATA / "speech").mkdir(parents=True, exist_ok=True)
        self.out = (DATA / "speech" / "train.pcm").open("wb")

    def wants(self, text: str) -> bool:
        reason = ("empty" if not text else "used before or in a tuning or test list" if plain(text) in self.used
                  else "a character the model does not know" if self.encode(text, self.pieces) is None else None)
        if reason:
            self.why[reason] = self.why.get(reason, 0) + 1
        return reason is None

    def add(self, corpus: str, name: str, text: str, sound: np.ndarray) -> None:
        if not SECONDS[0] <= len(sound) / RATE <= SECONDS[1]:
            self.why["too short or too long"] = self.why.get("too short or too long", 0) + 1
            return
        self.used.add(plain(text))
        self.out.write(sound.tobytes())
        self.table.append({"corpus": corpus, "name": name, "start": self.place, "length": len(sound), "text": text})
        self.place += len(sound)


def as_samples(data: bytes) -> np.ndarray:
    rate, sound = wavfile.read(io.BytesIO(data))
    assert sound.dtype == np.int16 and sound.ndim == 1
    if rate == RATE:
        return sound
    import soxr

    return soxr.resample(sound, rate, RATE)


def one_of_each(names: dict[str, str], seed: int) -> dict[str, str]:
    """Of recordings with the same text, one drawn at random. names: recording to text."""
    order = np.random.default_rng([SEED, seed]).permutation(sorted(names))
    seen, out = set(), {}
    for name in order:
        key = plain(names[name])
        if key not in seen:
            seen.add(key)
            out[str(name)] = names[name]
    return out


def fleurs(w: Writer) -> None:
    rows = {r["file"]: r["text"] for r in read_json(second.LISTS / "train_fleurs.json")}
    wanted = {k: v for k, v in one_of_each(rows, 1).items() if w.wants(v)}
    with tarfile.open(DATA / "fleurs" / "train.tar.gz", "r|gz") as tar:
        for member in tar:
            name = member.name.rsplit("/", 1)[-1]
            if name in wanted:
                rate, data = wavfile.read(io.BytesIO(tar.extractfile(member).read()))
                w.add("fleurs", name, wanted[name], np.round(np.clip(noises.as_float(data, rate), -1, 1) * 32767).astype(np.int16))


def aishell(w: Writer) -> None:
    held = {r["reader"] for r in read_json(second.LISTS / "tuning_aishell.json")}
    said = {n: t for n, t in second.aishell_transcripts().items()
            if int(n[7:11]) <= LAST_TRAINING_READER and n[6:11] not in held and re.fullmatch(f"[{HAN}]+", t)}
    wanted = {k: v for k, v in one_of_each(said, 2).items() if w.wants(v)}
    with tarfile.open(DATA / "aishell" / "data_aishell.tgz", "r|gz") as tar:
        for member in tar:
            if member.name.endswith(".tar.gz") and int(re.search(r"S(\d{4})\.tar", member.name)[1]) <= LAST_TRAINING_READER:
                with tarfile.open(fileobj=io.BytesIO(tar.extractfile(member).read()), mode="r:gz") as reader:
                    for m in reader:
                        name = m.name.rsplit("/", 1)[-1][:-4]
                        if m.name.endswith(".wav") and name in wanted:
                            assert "train/" in m.name, m.name
                            w.add("aishell-1", name, wanted[name], as_samples(reader.extractfile(m).read()))


def aishell3_text(line: str) -> tuple[str, str | None]:
    """'SSB00050001.wav<tab>广 guang3 州 zhou1' to the name and 广州. None if anything but characters and their sounds is in it."""
    name, rest = line.rstrip("\n").split("\t", 1)
    parts = rest.split()
    text = "".join(p for p in parts if re.fullmatch(f"[{HAN}]+", p))
    clean = all(re.fullmatch(f"[{HAN}]+|[a-zA-Z:üÜ]+[1-5]", p) for p in parts)
    return name, text if clean and text else None


def aishell3(w: Writer) -> None:
    path = DATA / "aishell3" / "data_aishell3.tgz"
    content = path.with_name("content.txt")
    if not content.exists():
        with tarfile.open(path, "r|gz") as tar:
            for member in tar:
                if re.search(r"train/content\.txt$", member.name):
                    content.write_bytes(tar.extractfile(member).read())
                    break
    said = {n: t for n, t in map(aishell3_text, content.read_text(encoding="utf-8").splitlines()) if t}
    wanted = {k: v for k, v in one_of_each(said, 3).items() if w.wants(v)}
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            name = member.name.rsplit("/", 1)[-1]
            if name in wanted and "train/" in member.name:
                w.add("aishell-3", name, wanted[name], as_samples(tar.extractfile(member).read()))


def about(table: list[dict]) -> dict:
    out = {}
    for corpus in ("fleurs", "aishell-1", "aishell-3"):
        rows = [r for r in table if r["corpus"] == corpus]
        out[corpus] = {"sentences": len(rows), "hours": round(sum(r["length"] for r in rows) / RATE / 3600, 2)}
    out["sha256 of the names in order"] = hashlib.sha256("\n".join(r["name"] for r in table).encode()).hexdigest()
    return out


def speech() -> None:
    w = Writer()
    for corpus in (fleurs, aishell, aishell3):
        corpus(w)
        print(corpus.__name__, len(w.table), "sentences so far,", round(w.place / RATE / 3600, 1), "h", flush=True)
    w.out.close()
    write_json(DATA / "speech" / "all.json", w.table, indent=None)
    write_json(DATA / "speech" / "train.json", w.table, indent=None)
    write_json(RESULTS / "speech.json", {"all": about(w.table), "left out": w.why})
    print(json.dumps({"all": about(w.table), "left out": w.why}, ensure_ascii=False))


def trim(hours: float) -> None:
    table = read_json(DATA / "speech" / "all.json")
    keep = [r["corpus"] == "fleurs" for r in table]
    left = hours * 3600 * RATE - sum(r["length"] for r, k in zip(table, keep) if k)
    for i in np.random.default_rng([SEED, 4]).permutation(len(table)):
        if left > 0 and not keep[i]:
            keep[i] = True
            left -= table[i]["length"]
    kept = [r for r, k in zip(table, keep) if k]
    write_json(DATA / "speech" / "train.json", kept, indent=None)
    old = read_json(RESULTS / "speech.json")
    write_json(RESULTS / "speech.json", {**old, "used": about(kept)})
    print(json.dumps(about(kept), ensure_ascii=False))


def noise() -> None:
    noises.prepare()
    folder = DATA / "noise"
    table = read_json(folder / "tables.json")
    place = sum(r[2] for r in table["places"])
    with zipfile.ZipFile(ROOT / "data" / "demand" / "STRAFFIC_16k.zip") as z, (folder / "places.pcm").open("ab") as out:
        for microphone in noises.MICROPHONES:  # street traffic: training noise since the second session, and in no other set any more
            inside = [n for n in z.namelist() if n.lower().endswith(f"{microphone}.wav")]
            rate, data = wavfile.read(io.BytesIO(z.read(inside[0])))
            assert len(inside) == 1 and rate == RATE and data.dtype == np.int16
            out.write(data.tobytes())
            table["places"].append([f"STRAFFIC-{microphone}", place, len(data)])
            place += len(data)
    place = sum(r[2] for r in table["wind"])
    with zipfile.ZipFile(DATA / "wind" / "wind_noise_dataset.zip") as z, (folder / "wind.pcm").open("ab") as out:
        for name in sorted(n for n in z.namelist() if n.startswith("artifitial_wind_noise/train/") and n.endswith(".wav")):
            rate, data = wavfile.read(io.BytesIO(z.read(name)))
            data = np.round(np.clip(noises.as_float(data, rate), -1, 1) * 32767).astype(np.int16)
            out.write(data.tobytes())
            table["wind"].append([f"made-{name.rsplit('/', 1)[-1][:-4]}", place, len(data)])
            place += len(data)
    assert (folder / "wind.pcm").stat().st_size == 2 * place
    write_json(folder / "tables.json", table)
    made = [r for r in table["wind"] if r[0].startswith("made")]
    print("generated wind", len(made), "recordings,", round(sum(r[2] for r in made) / RATE / 60, 1), "min")


def tuning() -> None:
    from tune.prepare import members

    held = {r["file"]: r for r in read_json(second.LISTS / "tuning_aishell.json")}
    folder = noises.AUDIO / "tuning" / "aishell"
    folder.mkdir(parents=True, exist_ok=True)
    for reader in sorted({r["reader"] for r in held.values()}):
        mine = {k: r for k, r in held.items() if r["reader"] == reader}
        for row, data in members(DATA / "aishell" / "train" / f"{reader}.tar.gz", mine):
            wavfile.write(folder / f"{row['clip']}.wav", RATE, data)
    print(len(list(folder.glob("*.wav"))), "AISHELL sentences of the tuning set")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "trim":
        trim(float(sys.argv[2]))
    else:
        {"test": new_test, "speech": speech, "noise": noise, "tuning": tuning}[what]()
