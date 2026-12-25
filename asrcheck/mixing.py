"""Add recorded street and metro noise to the clean recordings at a stated strength.

    python -m asrcheck.mixing            # writes work/audio/<condition>/*.wav and results/mixing.json

The noise is added by calculation. Nobody spoke in a street or a train for this test, so the
raised voice, the echo and the phone's own noise filter of a real call are all missing.
"""
import io
import json
import sys
import zipfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from asrcheck.sampling import AUDIO, CLIPS, ROOT

RATE = 16000
SEED = 20261226
NOISES = {"street": "STRAFFIC", "metro": "TMETRO"}
LEVELS = {"mild": 5, "strong": -5}  # speech level minus noise level, in dB
CONDITIONS = {"quiet": None, **{f"{n}_{level}": (n, db) for n in NOISES for level, db in LEVELS.items()}}
# Threshold and pilot clips use the first minute of a noise recording, test clips the rest.
NOISE_WINDOW = {"threshold": (0.0, 60.0), "pilot": (0.0, 60.0), "test": (60.0, 300.0)}
FRAME = 320  # 20 ms
BAND = butter(4, [300, 3400], btype="bandpass", fs=RATE, output="sos")


def read(path_or_bytes) -> np.ndarray:
    rate, data = wavfile.read(path_or_bytes)
    assert rate == RATE and data.ndim == 1, "expected one channel at 16 kHz"
    if data.dtype == np.int16:
        data = data / 32768
    return np.asarray(data, dtype=np.float64)


def frame_power(audio: np.ndarray) -> np.ndarray:
    frames = audio[:len(audio) // FRAME * FRAME].reshape(-1, FRAME)
    return (frames**2).mean(axis=1) + 1e-12


def speech_power(audio: np.ndarray) -> float:
    """Mean power of the frames with a voice in them, so pauses do not make speech look quiet."""
    power = frame_power(audio)
    return float(power[power > np.percentile(power, 95) * 10 ** (-30 / 10)].mean())


def add_noise(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> tuple[np.ndarray, float]:
    """Scale the noise so that speech is snr_db above it. Returns the mix and its peak before limiting."""
    gain = (speech_power(speech) / np.mean(noise**2) / 10 ** (snr_db / 10)) ** 0.5
    mix = speech + gain * noise
    peak = float(np.abs(mix).max())
    return (mix * 0.99 / peak if peak > 0.99 else mix), peak


def voice_band_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> float:
    """The same mix measured only between 300 and 3400 Hz, where most of the words are."""
    gain = (speech_power(speech) / np.mean(noise**2) / 10 ** (snr_db / 10)) ** 0.5
    return 10 * np.log10(speech_power(sosfilt(BAND, speech)) / np.mean(sosfilt(BAND, gain * noise) ** 2))


def noise_track(name: str) -> np.ndarray:
    """Channel 1 of the 16 microphones."""
    with zipfile.ZipFile(ROOT / "data" / "demand" / f"{name}_16k.zip") as z:
        inside = [n for n in z.namelist() if n.lower().endswith("ch01.wav")]
        assert len(inside) == 1, inside
        return read(io.BytesIO(z.read(inside[0])))


def save(path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, RATE, np.round(np.clip(audio, -1, 1) * 32767).astype(np.int16))


def main(levels=LEVELS, splits=("test", "threshold"), record=True) -> list[dict]:
    clips = [c for c in json.loads(CLIPS.read_text(encoding="utf-8")) if c["split"] in splits]
    rows = []
    for number, (noise_name, source) in enumerate(NOISES.items()):
        track = noise_track(source)
        for clip in clips:
            speech = read(AUDIO / "quiet" / f"{clip['clip']}.wav")
            low, high = NOISE_WINDOW[clip["split"]]
            rng = np.random.default_rng([SEED, number, int(clip["clip"].split("-")[1]), len(clip["split"])])
            start = int(rng.uniform(low * RATE, min(high * RATE, len(track)) - len(speech)))
            piece = track[start:start + len(speech)]
            for level, db in levels.items():
                mix, peak = add_noise(speech, piece, db)
                save(AUDIO / f"{noise_name}_{level}" / f"{clip['clip']}.wav", mix)
                rows.append({"clip": clip["clip"], "condition": f"{noise_name}_{level}", "snr_db": db,
                             "noise_from_s": round(start / RATE, 2), "turned_down": peak > 0.99,
                             "voice_band_snr_db": round(voice_band_snr(speech, piece, db), 1)})
    if record:
        (ROOT / "results" / "mixing.json").write_text(json.dumps(rows, indent=0) + "\n", encoding="utf-8", newline="\n")
    for name in dict.fromkeys(r["condition"] for r in rows):
        part = [r for r in rows if r["condition"] == name]
        print(name, len(part), "files; voice-band level", round(float(np.median([r["voice_band_snr_db"] for r in part])), 1),
              "dB; turned down", sum(r["turned_down"] for r in part))
    return rows


if __name__ == "__main__":
    if "--pilot" in sys.argv:
        main({f"{db}dB": db for db in (10, 5, 0, -5, -10)}, ("pilot",), record=False)
    else:
        main()
