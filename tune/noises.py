"""Noise recordings of the second version, and the mixes that are listened to for tuning and testing.

    python -m tune.noises prepare     # noise for training, as one file per kind
    python -m tune.noises mix tuning  # writes the sound files and results/v2/lists/mixing_tuning.json
    python -m tune.noises mix test
"""
import io
import re
import sys
import tarfile
import zipfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from asrcheck.mixing import RATE, add_noise, noise_track, save, voice_band_snr
from asrcheck.sampling import ROOT
from tune.paths import DATA, LISTS, RUNS, read_json, write_json

SEED = 20261231
PLACES = ("TBUS", "TCAR", "PSTATION", "SPSQUARE", "PCAFETER")
MICROPHONES = ("ch01", "ch06", "ch11", "ch16")  # the same five minutes heard by four of the 16 microphones
WIND_SESSIONS_FOR_TUNING = 6
LEVELS = {"street": {"mild": 5, "strong": -5}, "metro": {"mild": 5, "strong": -5}, "wind": {"mild": -5, "strong": -15}}
METRO_SECONDS = {"tuning": (0, 60), "test": (60, 300)}  # the same recording, split in time
CONDITIONS = ("quiet", *(f"{noise}_{level}" for noise in LEVELS for level in LEVELS[noise]))
STRONG = ("street_strong", "metro_strong", "wind_strong")
AUDIO = RUNS / "audio"


def as_float(data: np.ndarray, rate: int) -> np.ndarray:
    data = data / 32768 if data.dtype == np.int16 else data
    data = np.asarray(data if data.ndim == 1 else data[:, 0], dtype=np.float64)
    if rate != RATE:
        assert rate % RATE == 0
        data = resample_poly(data, 1, rate // RATE)
    return data


def phone_wind() -> dict[str, list[str]]:
    """The clips of every session. A session is the number in front: 012_009.wav is clip 9 of session 12."""
    with zipfile.ZipFile(DATA / "wind" / "wind_noise_dataset.zip") as z:
        names = sorted(n for n in z.namelist() if n.startswith("mobilephone_wind_noise/") and n.endswith(".wav"))
    sessions: dict[str, list[str]] = {}
    for name in names:
        sessions.setdefault(re.search(r"/(\d{3})_\d{3}\.wav$", name)[1], []).append(name)
    return sessions


def tuning_sessions() -> list[str]:
    return sorted(np.random.default_rng(SEED).permutation(sorted(phone_wind()))[:WIND_SESSIONS_FOR_TUNING].tolist())


def phone_wind_clips(tuning: bool) -> list[np.ndarray]:
    """One array per session, its clips one after the other. Only the tuning sessions, or only the others."""
    held = tuning_sessions()
    out = []
    with zipfile.ZipFile(DATA / "wind" / "wind_noise_dataset.zip") as z:
        for session, names in phone_wind().items():
            if (session in held) == tuning:
                clips = [as_float(*wavfile.read(io.BytesIO(z.read(n)))[::-1]) for n in names]
                out.append(np.concatenate(clips))
    return out


def prepare() -> None:
    folder = DATA / "noise"
    folder.mkdir(parents=True, exist_ok=True)
    table = {"places": [], "wind": []}
    with (folder / "places.pcm").open("wb") as out:
        place = 0
        for name in PLACES:
            with zipfile.ZipFile(DATA / "demand" / f"{name}_16k.zip") as z:
                for microphone in MICROPHONES:
                    inside = [n for n in z.namelist() if n.lower().endswith(f"{microphone}.wav")]
                    assert len(inside) == 1, inside
                    rate, data = wavfile.read(io.BytesIO(z.read(inside[0])))
                    assert rate == RATE and data.dtype == np.int16
                    out.write(data.tobytes())
                    table["places"].append([f"{name}-{microphone}", place, len(data)])
                    place += len(data)
    with (folder / "wind.pcm").open("wb") as out:
        place = 0
        for k, clip in enumerate(phone_wind_clips(tuning=False)):
            data = np.round(np.clip(clip, -1, 1) * 32767).astype(np.int16)
            out.write(data.tobytes())
            table["wind"].append([f"session-{k}", place, len(data)])
            place += len(data)
    write_json(folder / "tables.json", table)
    for kind, rows in table.items():
        print(kind, len(rows), "recordings,", round(sum(r[2] for r in rows) / RATE / 60, 1), "min")
    print("wind sessions kept for tuning:", tuning_sessions())


def tracks(split: str) -> dict[str, list[tuple[str, np.ndarray]]]:
    """The noise recordings a set may use. Tuning and test share one recording, the metro, but never a part of it."""
    low, high = (RATE * s for s in METRO_SECONDS[split])
    metro = [(f"TMETRO {low // RATE}-{high // RATE} s", noise_track("TMETRO")[low:high])]
    if split == "tuning":
        wind = [np.concatenate([a] * int(np.ceil(31 * RATE / len(a)))) for a in phone_wind_clips(tuning=True)]
        return {"street": [("STRAFFIC 0-60 s", noise_track("STRAFFIC")[:60 * RATE])], "metro": metro,
                "wind": [(f"phone session {s}", a) for s, a in zip(tuning_sessions(), wind)]}
    street = []
    for path in sorted((DATA / "chime3").glob("*.wav")):
        rate, data = wavfile.read(path, mmap=True)
        assert rate == RATE and data.dtype == np.int16
        street.append((path.stem, data))
    assert len(street) == 4, "expected the four CHiME-3 street recordings"
    with zipfile.ZipFile(DATA / "rwth" / "wind_noise_database.zip") as z:
        wind = [(n, as_float(*wavfile.read(io.BytesIO(z.read(f"outdoors/{n}.wav")))[::-1])) for n in ("wind_normal", "wind_strong")]
    return {"street": street, "metro": metro, "wind": wind}


def speech(split: str) -> dict[str, np.ndarray]:
    """The recordings of a FLEURS list, by clip name."""
    archive = {"tuning": "dev", "test": "test"}[split]
    wanted = {c["file"]: c["clip"] for c in read_json(LISTS / f"{split}.json")}
    out = {}
    with tarfile.open(ROOT / "data" / "fleurs" / f"{archive}.tar.gz", "r|gz") as tar:
        for member in tar:
            clip = wanted.get(member.name.rsplit("/", 1)[-1])
            if clip:
                rate, data = wavfile.read(io.BytesIO(tar.extractfile(member).read()))
                assert rate == RATE and data.ndim == 1
                out[clip] = as_float(data, rate).astype(np.float32)
    assert len(out) == len(wanted)
    return out


def mix(split: str) -> list[dict]:
    voices, rows = speech(split), []
    for clip, voice in voices.items():
        save(AUDIO / split / "quiet" / f"{clip}.wav", voice)
    for number, (noise, recordings) in enumerate(tracks(split).items()):
        for clip, voice in sorted(voices.items()):
            rng = np.random.default_rng([SEED, number, int(clip.split("-")[1]), len(split)])
            name, track = recordings[rng.integers(len(recordings))]
            start = int(rng.integers(len(track) - len(voice)))
            piece = np.asarray(track[start:start + len(voice)], dtype=np.float64)
            piece = piece / 32768 if track.dtype == np.int16 else piece
            for level, db in LEVELS[noise].items():
                mixed, peak = add_noise(voice.astype(np.float64), piece, db)
                save(AUDIO / split / f"{noise}_{level}" / f"{clip}.wav", mixed)
                rows.append({"clip": clip, "condition": f"{noise}_{level}", "noise": name, "from_s": round(start / RATE, 2),
                             "snr_db": db, "voice_band_snr_db": round(voice_band_snr(voice.astype(np.float64), piece, db), 1),
                             "turned_down": bool(peak > 0.99)})
    write_json(LISTS / f"mixing_{split}.json", rows, indent=0)
    for name in CONDITIONS[1:]:
        part = [r for r in rows if r["condition"] == name]
        print(name, len(part), "files; voice band", round(float(np.median([r["voice_band_snr_db"] for r in part])), 1), "dB")
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        mix(sys.argv[2])
