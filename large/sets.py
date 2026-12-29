"""Which sentences and which noise recordings belong to which set, from the second session on (docs/design.md, section 35).

    python -m large.sets check                # stops if a sentence or a noise recording is in two sets
    python -m large.sets lists                # draws results/v3/lists/choosing.json and confirming.json
    python -m large.sets mix choosing         # writes the sound files and results/v3/lists/mixing_<set>.json

A noise recording belongs to one set as a whole. Two pieces of one recording never serve in two sets.
"""
import io
import json
import sys
import tarfile

import numpy as np
from scipy.io import wavfile

from asrcheck.mixing import RATE, add_noise, noise_track, save, voice_band_snr
from asrcheck.sampling import CLIPS, ROOT, eligible, read_table
from tune import noises
from tune.paths import DATA, WORK, read_json, write_json
from tune.paths import LISTS as OLD

LISTS = ROOT / "results" / "v3" / "lists"
AUDIO = WORK / "work" / "v3" / "audio"
SEED = 20270610
SETS = {"choosing": "dev", "confirming": "test"}  # the part of FLEURS

# Every noise recording that is used anywhere, by set. "own" are phone recordings that may still come; they can only go into the closed test.
STREET = {"choosing": ("BGD_150211_020_STR.CH5", "BGD_150211_030_STR.CH5"), "confirming": ("BGD_150203_010_STR.CH5", "BGD_150212_040_STR.CH5"),
          "closed": ("BGD_150212_050_STR.CH5",)}
AACHEN = {"confirming": ("outdoors/wind_normal", "outdoors/wind_strong"),
          "closed": ("audio_booth/constant_wind", "audio_booth/varying_wind")}
CLOSED_CHIME = ("BGD_150203_010_PED", "BGD_150203_020_PED", "BGD_150205_030_PED", "BGD_150211_040_PED",
                "BGD_150204_010_BUS", "BGD_150204_020_BUS", "BGD_150204_030_BUS", "BGD_150204_040_BUS")
TRAINING_PLACES = (*noises.PLACES, "STRAFFIC")
PHONE_SESSIONS_CHOOSING = ("001", "008", "011", "014", "018", "032")
CONDITIONS = {"choosing": ("quiet", "street_mild", "street_strong", "wind_mild", "wind_strong"), "confirming": noises.CONDITIONS,
              "closed": ("quiet", "street_mild", "street_strong", "bus_mild", "bus_strong", "wind_mild", "wind_strong")}


def path_of(name: str):
    """The list of the closed set was drawn first and is called test.json."""
    return LISTS / ("test.json" if name == "closed" else f"{name}.json")


def strong(name: str) -> tuple[str, ...]:
    return tuple(c for c in CONDITIONS[name] if c.endswith("_strong"))


def mild(name: str) -> tuple[str, ...]:
    return tuple(c for c in CONDITIONS[name] if c.endswith("_mild"))


def recordings_by_set(sessions=None) -> dict[str, set[str]]:
    """Names of the recordings of each set. sessions: all phone sessions, when the archive is there."""
    phone = {f"phone session {s}" for s in PHONE_SESSIONS_CHOOSING}
    return {
        "training": {f"DEMAND {p}" for p in TRAINING_PLACES} | {"SLR28 point noises", "generated wind, training part"}
        | {f"phone session {s}" for s in sessions or () if s not in PHONE_SESSIONS_CHOOSING},
        "choosing": {f"CHiME-3 {s}" for s in STREET["choosing"]} | phone,
        "confirming": {f"CHiME-3 {s}" for s in STREET["confirming"]} | {"DEMAND TMETRO"} | {f"Aachen {s}" for s in AACHEN["confirming"]},
        "closed": {f"CHiME-3 {s}" for s in STREET["closed"]} | {f"CHiME-3 {s}" for s in CLOSED_CHIME} | {f"Aachen {s}" for s in AACHEN["closed"]} | {"own phone recordings"}}


def check() -> dict:
    """Recordings and sentences: each in one set only."""
    from large.prepare import kept_out, plain

    archive = DATA / "wind" / "wind_noise_dataset.zip"
    sessions = sorted(noises.phone_wind()) if archive.exists() else None
    if sessions:
        assert tuple(noises.tuning_sessions()) == PHONE_SESSIONS_CHOOSING
    sets = recordings_by_set(sessions)
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not sets[a] & sets[b], f"in {a} and in {b}: {sets[a] & sets[b]}"
    for name in SETS:
        path = LISTS / f"mixing_{name}.json"
        if path.exists():
            used = {r["noise"] for r in read_json(path)}
            assert used <= sets[name], f"{name} uses {used - sets[name]}"
    said = {n: {plain(c["reference"]) for c in read_json(LISTS / f"{n}.json")} for n in SETS}
    said["closed"] = {plain(c["reference"]) for c in read_json(LISTS / "test.json")}
    for a, b in (("choosing", "confirming"), ("choosing", "closed"), ("confirming", "closed")):
        assert not said[a] & said[b], f"a sentence is in {a} and in {b}"
    outside = kept_out()
    assert all(s <= outside for s in said.values()), "a sentence of a set would be allowed in the training"
    return {**{f"{n} recordings": len(v) for n, v in sets.items()}, **{f"{n} sentences": len(v) for n, v in said.items()}}


def lists() -> None:
    """Choosing: every recording of the 131 suitable development sentences. Confirming: one recording of each of the 299 test sentences."""
    rows = [r for group in eligible(read_table(ROOT / "data" / "fleurs" / "dev.tsv")).values() for r in group]
    rows.sort(key=lambda r: (int(r["sentence"]), r["file"]))
    write_json(LISTS / "choosing.json", [{"clip": f"choose-{k:03d}", **{x: r[x] for x in ("sentence", "file", "reference", "seconds")}} for k, r in enumerate(rows)], indent=0)
    first = [c for c in json.loads(CLIPS.read_text(encoding="utf-8")) if c["split"] == "test"]
    second = read_json(OLD / "test.json")
    # The recordings are the ones the first two versions had drawn. "before" says what the sentence has been used for.
    rows = [{**c, "before": "first version only"} for c in first] + [{**c, "before": "second version's test, choices of the first session"} for c in second]
    rows.sort(key=lambda r: int(r["sentence"]))
    write_json(LISTS / "confirming.json", [{"clip": f"confirm-{k:03d}", **{x: r[x] for x in ("sentence", "file", "reference", "seconds", "before")}} for k, r in enumerate(rows)], indent=0)
    print({n: (len(read_json(LISTS / f"{n}.json")), len({r["sentence"] for r in read_json(LISTS / f"{n}.json")})) for n in SETS})


def tracks(name: str) -> dict[str, list[tuple[str, np.ndarray]]]:
    street = []
    for stem in STREET[name]:
        rate, data = wavfile.read(DATA / "chime3" / f"{stem}.wav", mmap=True)
        assert rate == RATE and data.dtype == np.int16
        street.append((f"CHiME-3 {stem}", data))
    if name == "choosing":  # no metro: the only recording of one is needed for confirming
        wind = [(f"phone session {s}", np.concatenate([a] * int(np.ceil(31 * RATE / len(a)))))
                for s, a in zip(noises.tuning_sessions(), noises.phone_wind_clips(tuning=True))]
        return {"street": street, "wind": wind}
    import zipfile

    with zipfile.ZipFile(DATA / "rwth" / "wind_noise_database.zip") as z:
        wind = [(f"Aachen {n}", noises.as_float(*wavfile.read(io.BytesIO(z.read(f"{n}.wav")))[::-1])) for n in AACHEN["confirming"]]
    return {"street": street, "metro": [("DEMAND TMETRO", noise_track("TMETRO"))], "wind": wind}


def speech(name: str) -> dict[str, np.ndarray]:
    wanted, out = {c["file"]: c["clip"] for c in read_json(LISTS / f"{name}.json")}, {}
    with tarfile.open(ROOT / "data" / "fleurs" / f"{SETS[name]}.tar.gz", "r|gz") as tar:
        for member in tar:
            clip = wanted.get(member.name.rsplit("/", 1)[-1])
            if clip:
                rate, data = wavfile.read(io.BytesIO(tar.extractfile(member).read()))
                assert rate == RATE and data.ndim == 1
                out[clip] = noises.as_float(data, rate).astype(np.float32)
    assert len(out) == len(wanted)
    return out


def mix(name: str) -> None:
    """As in the second version: one recording and one place in it for each sentence, the same for both strengths."""
    voices, rows = speech(name), []
    for clip, voice in voices.items():
        save(AUDIO / name / "quiet" / f"{clip}.wav", voice)
    for number, (noise, recordings) in enumerate(tracks(name).items()):
        for clip, voice in sorted(voices.items()):
            rng = np.random.default_rng([SEED, number, int(clip.split("-")[1]), len(name)])
            label, track = recordings[rng.integers(len(recordings))]
            start = int(rng.integers(len(track) - len(voice)))
            piece = np.asarray(track[start:start + len(voice)], dtype=np.float64)
            piece = piece / 32768 if track.dtype == np.int16 else piece
            for level, db in noises.LEVELS[noise].items():
                mixed, _ = add_noise(voice.astype(np.float64), piece, db)
                save(AUDIO / name / f"{noise}_{level}" / f"{clip}.wav", mixed)
                rows.append({"clip": clip, "condition": f"{noise}_{level}", "noise": label, "from_s": round(start / RATE, 2), "snr_db": db,
                             "voice_band_snr_db": round(voice_band_snr(voice.astype(np.float64), piece, db), 1)})
    write_json(LISTS / f"mixing_{name}.json", rows, indent=0)
    for condition in CONDITIONS[name][1:]:
        part = [r["voice_band_snr_db"] for r in rows if r["condition"] == condition]
        print(name, condition, len(part), "files; voice band", round(float(np.median(part)), 1), "dB")


def recordings(name: str) -> list:
    """(condition, clip, sound file), and the sentences with English words that belong to the same part of FLEURS."""
    clips = [c["clip"] for c in read_json(path_of(name))]
    out = [(c, k, AUDIO / name / c / f"{k}.wav") for c in CONDITIONS[name] for k in clips]
    if name == "closed":  # no sentences with English words
        return out
    return out + [("english", r["clip"], AUDIO / "english" / f"{r['clip']}.wav") for r in read_json(LISTS / "english.json") if r["part"] == SETS[name]]


if __name__ == "__main__":
    if sys.argv[1] == "mix":
        mix(sys.argv[2])
    else:
        print({"check": check, "lists": lists}[sys.argv[1]]() or "")
