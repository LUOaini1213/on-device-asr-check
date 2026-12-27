"""The stretches of the four CHiME-3 street recordings that the old test mixes use, small enough to be brought to a rented machine by hand.

    python scripts/street_pack.py pack C:/somewhere/street      # pieces of 9 MB, from the full recordings
    python scripts/street_pack.py unpack /content/street        # writes the recordings again, silent where nothing was used

The server of the original is slow from some places (15 minutes for a file). tune.noises mix test gives the same mixes from both; compare the sound
files with "sums", which prints one SHA-256 over all of them.
"""
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tune.noises import AUDIO  # noqa: E402
from tune.paths import DATA, LISTS, read_json  # noqa: E402

RATE = 16000
MARGIN = 2  # seconds
PIECE = 9_000_000


def pack(folder: Path) -> None:
    seconds = {c["clip"]: c["seconds"] for c in read_json(LISTS / "test.json")}
    buffer = io.BytesIO()
    rows = [r for r in read_json(LISTS / "mixing_test.json") if r["condition"] == "street_strong"]
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as z:
        for path in sorted((DATA / "chime3").glob("*.wav")):
            rate, data = wavfile.read(path)
            keep = np.zeros(len(data), dtype=bool)
            for r in rows:
                if r["noise"] == path.stem:
                    start = r["from_s"] - MARGIN
                    keep[max(0, int(start * RATE)):int((start + seconds[r["clip"]] + 2 * MARGIN) * RATE)] = True
            out = io.BytesIO()
            soundfile.write(out, np.where(keep, data, 0).astype(np.int16), rate, format="FLAC", subtype="PCM_16")
            z.writestr(path.stem + ".flac", out.getvalue())
            print(path.stem, round(keep.mean() * len(data) / RATE / 60, 1), "min used,", len(out.getvalue()), "bytes")
    data = buffer.getvalue()
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(data), PIECE):
        (folder / f"street-{k // PIECE:02d}.bin").write_bytes(data[k:k + PIECE])
    print(len(data), "bytes in", len(list(folder.glob("street-*.bin"))), "pieces", hashlib.sha256(data).hexdigest())


def unpack(folder: Path) -> None:
    data = b"".join(p.read_bytes() for p in sorted(folder.glob("street-*.bin")))
    print(len(data), hashlib.sha256(data).hexdigest())
    (DATA / "chime3").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            sound, rate = soundfile.read(io.BytesIO(z.read(name)), dtype="int16")
            wavfile.write(DATA / "chime3" / name.replace(".flac", ".wav"), rate, sound)


def sums() -> None:
    for part in ("tuning", "test"):
        h, paths = hashlib.sha256(), sorted((AUDIO / part).rglob("*.wav"))
        for path in paths:
            h.update(path.relative_to(AUDIO).as_posix().encode() + path.read_bytes())
        print(part, len(paths), h.hexdigest()[:24])


if __name__ == "__main__":
    {"pack": pack, "unpack": unpack}[sys.argv[1]](Path(sys.argv[2])) if sys.argv[1] != "sums" else sums()
