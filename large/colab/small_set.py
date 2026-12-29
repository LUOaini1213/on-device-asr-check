"""A small set for the timing test and for trying to move a run between machines: 700 sentences by the two readers of the tuning set.

    ASR_WORK=/content/small python large/colab/small_set.py /content/work

Weights trained on it are thrown away. Noise, code and models are links to the real folder.
"""
import io
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tune.paths import DATA, WORK, write_json  # noqa: E402

real = Path(sys.argv[1])
DATA.mkdir(parents=True, exist_ok=True)
for name in ("code", "models"):
    if not (WORK / name).exists():
        os.symlink(real / name, WORK / name)
for name in ("noise", "slr28"):
    if not (DATA / name).exists():
        os.symlink(real / "data" / name, DATA / name)
said = {}
for line in (real / "data" / "aishell" / "aishell_transcript_v0.8.txt").read_text(encoding="utf-8").splitlines():
    name, text = line.split(maxsplit=1)
    said[name] = text.replace(" ", "")
(DATA / "speech").mkdir(exist_ok=True)
table, place = [], 0
with (DATA / "speech" / "train.pcm").open("wb") as out:
    for reader in ("S0088", "S0100"):
        with tarfile.open(real / "data" / "aishell" / "train" / f"{reader}.tar.gz", "r|gz") as tar:
            for member in tar:
                name = member.name.rsplit("/", 1)[-1][:-4]
                if member.name.endswith(".wav") and name in said:
                    data = wavfile.read(io.BytesIO(tar.extractfile(member).read()))[1]
                    out.write(data.tobytes())
                    table.append({"corpus": "small", "name": name, "start": place, "length": len(data), "text": said[name]})
                    place += len(data)
write_json(DATA / "speech" / "train.json", table, indent=None)
write_json(DATA / "speech" / "english.json", [], indent=None)
(DATA / "speech" / "english.pcm").write_bytes(np.zeros(16000, np.int16).tobytes())
print(len(table), "sentences,", round(place / 16000 / 60, 1), "min")
