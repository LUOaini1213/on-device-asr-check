"""The closed test: mixed once, listened to once, judged once (docs/design.md, sections 28, 30, 42 and 44).

    python scripts/fetch_closed.py speech && python scripts/fetch_closed.py places
    python -m large.closed mix
    python -m large.live published --set closed                  # and: published --blank 1.5, main-1-int8 --blank 1. No other system is let in.
    python -m large.closed judge

250 THCHS-30 sentences without noise and in street, bus and wind noise, from recordings that nothing was trained, chosen or confirmed on.
"""
import io
import json
import sys
import zipfile

import numpy as np
from scipy.io import wavfile

from asrcheck.mixing import RATE, add_noise, save, voice_band_snr
from large import sets
from large.judge import MILD_LIMIT, QUIET_LIMIT, Counts
from tune import noises
from tune.paths import DATA, RESULTS, read_json, write_json

SYSTEMS = (("published", 0.0), ("published", 1.5), ("main-1-int8", 1.0))
SHIPPED, BEST, OURS = "published", "published-blank1.5", "main-1-int8-blank1"
GOAL, WORTH = 0.10, 0.05  # mark L1 against the file as shipped; the least the training itself must bring
BOOTH = {"constant": "audio_booth/constant_wind/mic_dist_10cm/mic1_10cm.wav", "varying": "audio_booth/varying_wind/mic1_10cm.wav"}
LEVELS = {"street": noises.LEVELS["street"], "bus": noises.LEVELS["metro"], "wind": noises.LEVELS["wind"]}
SEED = 20270629
OUT = RESULTS.parent / "v3" / "closed"


def halves(clips: list[str], number: int) -> set[str]:
    """Half of the sentences, drawn once for each noise."""
    order = np.random.default_rng([SEED, number]).permutation(sorted(clips))
    return set(order[: len(order) // 2].tolist())


def draw(clips: list[str]) -> list[dict]:
    """Which recording each sentence gets, and which place in it (as a share of what is possible)."""
    fifth, steady, rows = halves(clips, 0), halves(clips, 2), []
    walkers, buses = ([s for s in sets.CLOSED_CHIME if s.endswith(end)] for end in ("PED", "BUS"))
    for number, noise in enumerate(LEVELS):
        for clip in sorted(clips):
            rng = np.random.default_rng([SEED, number, int(clip.split("-")[1])])
            if noise == "street":
                name, part = (sets.STREET["closed"][0], "street junction") if clip in fifth else (f"{walkers[rng.integers(len(walkers))]}.CH5", "pedestrian areas")
            elif noise == "bus":
                name, part = f"{buses[rng.integers(len(buses))]}.CH5", "bus"
            else:
                name = "constant" if clip in steady else "varying"
                part = f"{name} wind"
            rows.append({"clip": clip, "noise": noise, "recording": name, "part": part, "place": float(rng.random())})
    return rows


def track(noise: str, name: str) -> np.ndarray:
    if noise == "wind":
        with zipfile.ZipFile(DATA / "rwth" / "wind_noise_database.zip") as z:
            rate, data = wavfile.read(io.BytesIO(z.read(BOOTH[name])))
    else:
        found = [p for p in (DATA / "chime3" / f"{name}.wav", DATA / "chime3_new" / f"{name}.wav") if p.exists()]
        rate, data = wavfile.read(found[0], mmap=True)
    assert rate == RATE and data.ndim == 1 and data.dtype == np.int16
    return data


def mix() -> None:
    clips = [r["clip"] for r in read_json(sets.path_of("closed"))]
    voices = {}
    for clip in clips:
        rate, data = wavfile.read(DATA / "thchs30" / "test" / f"{clip}.wav")
        assert rate == RATE and data.ndim == 1
        voices[clip] = noises.as_float(data, rate)
        save(sets.AUDIO / "closed" / "quiet" / f"{clip}.wav", voices[clip].astype(np.float32))
    rows = []
    for r in draw(clips):
        voice, noise = voices[r["clip"]], track(r["noise"], r["recording"])
        start = int(r["place"] * (len(noise) - len(voice)))
        assert len(noise) > len(voice)
        piece = np.asarray(noise[start:start + len(voice)], dtype=np.float64) / 32768
        for level, db in LEVELS[r["noise"]].items():
            mixed, _ = add_noise(voice, piece, db)
            save(sets.AUDIO / "closed" / f"{r['noise']}_{level}" / f"{r['clip']}.wav", mixed)
            rows.append({"clip": r["clip"], "condition": f"{r['noise']}_{level}", "noise": r["recording"], "part": r["part"], "from_s": round(start / RATE, 2), "snr_db": db,
                         "voice_band_snr_db": round(voice_band_snr(voice, piece, db), 1)})
    write_json(sets.LISTS / "mixing_closed.json", rows, indent=0)
    for condition in sets.CONDITIONS["closed"][1:]:
        part = [r["voice_band_snr_db"] for r in rows if r["condition"] == condition]
        print(condition, len(part), "files; voice band", round(float(np.median(part)), 1), "dB")


def marks(shipped: dict, best: dict) -> dict:
    """shipped, best: our file against the published one as shipped, and against it with its best setting."""
    clear = shipped["strong"]["high"] < 0
    return {
        "L1, strong noise, at least 10% fewer errors than as shipped, interval without zero": shipped["strong"]["fewer"] >= GOAL and clear,
        "L2, no noise, at most +0.3 points": shipped["quiet"]["points"] <= QUIET_LIMIT,
        "limit, mild noise, at most +0.3 points": shipped["mild"]["points"] <= MILD_LIMIT,
        "L3, strong wind alone, fewer errors, interval without zero": shipped["wind_strong"]["high"] < 0,
        "the training itself, at least 5% fewer than the published file with its best setting, interval without zero": best["strong"]["fewer"] >= WORTH and best["strong"]["high"] < 0}


def show(title: str, result: dict) -> None:
    print(title)
    for g, r in result.items():
        print(f"  {g:14s} {100 * r['base']:6.2f} -> {100 * r['rate']:6.2f}  {100 * r['points']:+.2f} ({100 * r['low']:+.2f} to {100 * r['high']:+.2f})  "
              f"{100 * r['fewer']:+.1f}% fewer ({100 * r['fewer_low']:+.1f} to {100 * r['fewer_high']:+.1f})")


def judge() -> None:
    target = OUT / "result.json"
    assert not target.exists(), "the closed test has been judged already"
    counts = Counts("closed")
    errors = {s: counts.errors(s) for s in (SHIPPED, BEST, OURS)}
    shipped, best, setting = (counts.compare(errors[a], errors[b]) for a, b in ((OURS, SHIPPED), (OURS, BEST), (BEST, SHIPPED)))
    for title, result in ((f"{OURS} against {SHIPPED}", shipped), (f"{OURS} against {BEST}", best), (f"{BEST} against {SHIPPED}", setting)):
        show(title, result)
    passed = marks(shipped, best)
    for name, ok in passed.items():
        print("PASSED" if ok else "MISSED", name)
    parts, mixing = {}, [r for r in read_json(sets.LISTS / "mixing_closed.json") if r["condition"].endswith("_strong")]
    for part in sorted({r["part"] for r in mixing}):
        clips, condition = {r["clip"] for r in mixing if r["part"] == part}, next(r["condition"] for r in mixing if r["part"] == part)
        some = Counts("closed", [r for r in counts.rows if r["clip"] in clips])
        parts[part] = {b: some.compare(some.errors(OURS), some.errors(b))[condition] for b in (SHIPPED, BEST)}
        print(f"  {part}, strong, {len(clips)} sentences:", ", ".join(f"{100 * r['base']:.2f} -> {100 * r['rate']:.2f} against {b}, {100 * r['fewer']:+.1f}% fewer "
              f"({100 * r['fewer_low']:+.1f} to {100 * r['fewer_high']:+.1f})" for b, r in parts[part].items()))
    write_json(target, {"against the file as shipped": shipped, "against the file with its best setting": best, "the setting alone, published file": setting,
                        "by recording place": parts, "marks": passed})


if __name__ == "__main__":
    print(json.dumps({"mix": mix, "judge": judge}[sys.argv[1]]() or ""))
