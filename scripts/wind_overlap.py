"""Is any training or tuning wind a copy of the test wind? Both are sorted into "normal" and "strong".

    python scripts/wind_overlap.py     # writes results/v2/wind_overlap.json

Every phone clip is slid along both test recordings and the best match is kept. 1 means the same sound, also when it is
louder or softer. To show that a copy would be found, a piece of each test recording is made softer, given other noise
at a quarter of its power, and searched in the same way.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tune.noises import as_float  # noqa: E402
from tune.paths import DATA, RESULTS, write_json  # noqa: E402

BAND = butter(4, [30, 1000], btype="bandpass", fs=16000, output="sos")


def best_match(piece: np.ndarray, long: np.ndarray, energy: np.ndarray) -> float:
    hits = fftconvolve(long, piece[::-1], mode="valid")
    power = energy[len(piece):] - energy[:-len(piece)]
    return float(np.max(np.abs(hits) / np.sqrt(power * np.sum(piece**2) + 1e-20)))


with zipfile.ZipFile(DATA / "rwth" / "wind_noise_database.zip") as z:
    test = [sosfiltfilt(BAND, as_float(*wavfile.read(io.BytesIO(z.read(f"outdoors/wind_{k}.wav")))[::-1])) for k in ("normal", "strong")]
sums = [np.cumsum(np.r_[0, t**2]) for t in test]
rng = np.random.default_rng(0)
known = []
for t, s in zip(test, sums):
    piece = t[400000:448000] * 0.3
    known.append(best_match(piece + rng.normal(size=len(piece)) * piece.std() / 2, t, s))
found = []
with zipfile.ZipFile(DATA / "wind" / "wind_noise_dataset.zip") as z:
    names = sorted(n for n in z.namelist() if n.startswith("mobilephone_wind_noise/") and n.endswith(".wav"))
    for name in names:
        clip = sosfiltfilt(BAND, as_float(*wavfile.read(io.BytesIO(z.read(name)))[::-1]))[800:-800]
        found.append(max(best_match(clip, t, s) for t, s in zip(test, sums)))
order = np.argsort(found)[::-1]
write_json(RESULTS / "wind_overlap.json", {
    "clips": len(names), "highest_match": round(found[order[0]], 3), "median_match": round(float(np.median(found)), 3),
    "highest": [[names[i].split("/", 1)[1], round(found[i], 3)] for i in order[:5]],
    "match_of_a_disturbed_copy": [round(k, 3) for k in known]})
print(len(names), "clips; best match", round(found[order[0]], 3), "; a disturbed copy gives", known)
