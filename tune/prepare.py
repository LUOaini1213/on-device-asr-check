"""Put the training speech into one long file of 16-bit samples, read piece by piece while training.

    python -m tune.prepare      # about 16 h of speech, 1.8 GB, under ASR_WORK
"""
import io
import tarfile

import numpy as np
from scipy.io import wavfile

from asrcheck.mixing import RATE
from tune.noises import AUDIO, as_float
from tune.paths import DATA, LISTS, read_json, write_json


def members(path, wanted: dict):
    """The wanted sound files of an archive, one after the other."""
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            row = wanted.get(member.name.rsplit("/", 1)[-1].removesuffix(".wav"))
            if row and member.name.endswith(".wav"):
                rate, data = wavfile.read(io.BytesIO(tar.extractfile(member).read()))
                assert rate == RATE and data.ndim == 1
                yield row, np.round(np.clip(as_float(data, rate), -1, 1) * 32767).astype(np.int16)


def main() -> None:
    fleurs = {r["file"].removesuffix(".wav"): r for r in read_json(LISTS / "train_fleurs.json")}
    aishell = read_json(LISTS / "train_aishell.json")
    sources = [("fleurs", DATA / "fleurs" / "train.tar.gz", fleurs)]
    for reader in sorted({r["reader"] for r in aishell}):
        sources.append(("aishell", DATA / "aishell" / "train" / f"{reader}.tar.gz", {r["file"]: r for r in aishell if r["reader"] == reader}))
    table, place = [], 0
    (DATA / "speech").mkdir(parents=True, exist_ok=True)
    with (DATA / "speech" / "train.pcm").open("wb") as out:
        for corpus, path, wanted in sources:
            found = 0
            for row, data in members(path, wanted):
                out.write(data.tobytes())
                table.append({"corpus": corpus, "start": place, "length": len(data), "text": row["text"]})
                place, found = place + len(data), found + 1
            assert found == len(wanted), f"{path.name}: {found} of {len(wanted)}"
            print(path.name, found, flush=True)
    write_json(DATA / "speech" / "train.json", table, indent=None)
    print(len(table), "recordings,", round(place / RATE / 3600, 2), "h")

    held = {r["file"]: r for r in read_json(LISTS / "tuning_aishell.json")}
    folder = AUDIO / "tuning" / "aishell"
    folder.mkdir(parents=True, exist_ok=True)
    for reader in sorted({r["reader"] for r in held.values()}):
        mine = {k: r for k, r in held.items() if r["reader"] == reader}
        for row, data in members(DATA / "aishell" / "train" / f"{reader}.tar.gz", mine):
            wavfile.write(folder / f"{row['clip']}.wav", RATE, data)


if __name__ == "__main__":
    main()
