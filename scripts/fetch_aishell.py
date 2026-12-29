"""The training speech of AISHELL-1 for the laptop, read once from the net and kept small.

    python scripts/fetch_aishell.py

The archive of 15.6 GB is never written to the disk. Kept is one recording of each sentence that is new to the training list and in no open or closed
set of any version, without loss (FLAC), one after the other in one file. The site gives no sum; ours from the rented machine is compared at the end.
Stops when less than 8 GB of the disk are free. Waits while the file PAUSE is there.
"""
import io
import json
import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_closed  # noqa: E402

from large.prepare import HAN, LAST_TRAINING_READER, as_samples, kept_out, one_of_each, plain  # noqa: E402
from tune import lists as second  # noqa: E402
from tune.paths import DATA, WORK, read_json, write_json  # noqa: E402

SUM, BYTES = "a4a0313cde0a933e0e01a451", 15582913665  # of the archive the large model was trained on
SECONDS = (1.0, 20.0)
RATE = 16000


class Slow(fetch_closed.Stream):
    def readinto(self, target) -> int:
        while (WORK / "PAUSE").exists():
            time.sleep(5)
        return super().readinto(target)


def wanted() -> dict[str, str]:
    held = {r["reader"] for r in read_json(second.LISTS / "tuning_aishell.json")}
    outside = kept_out() | {plain(r["text"]) for r in read_json(DATA / "speech" / "train.json")}
    said = {n: t for n, t in second.aishell_transcripts().items()
            if int(n[7:11]) <= LAST_TRAINING_READER and n[6:11] not in held and re.fullmatch(f"[{HAN}]+", t)}
    return {k: v for k, v in one_of_each(said, 2).items() if plain(v) not in outside}


def main() -> None:
    fetch_closed.NAME, fetch_closed.LEAST_FREE, fetch_closed.AHEAD = "/resources/33/data_aishell.tgz", 8_000_000_000, 3
    want = wanted()
    print(len(want), "sentences are wanted", flush=True)
    sizes = {}
    for host in fetch_closed.HOSTS:
        try:
            with fetch_closed.ask(host + fetch_closed.NAME, 0, 0) as reply:
                sizes[host] = int(reply.headers["Content-Range"].split("/")[1])
        except OSError as error:
            print(host, "does not answer:", error)
    print("size of the archive by mirror:", sizes, flush=True)
    assert sizes and set(sizes.values()) == {BYTES}, "another file than the one the large model was trained on"
    stream, table, place, seconds = Slow(sizes), [], 0, 0.0
    target = DATA / "speech" / "more.flac"
    with target.open("wb") as out, tarfile.open(fileobj=io.BufferedReader(stream, 1 << 20), mode="r|gz") as tar:
        for member in tar:
            found = re.search(r"S(\d{4})\.tar\.gz$", member.name)
            if not found or int(found[1]) > LAST_TRAINING_READER:
                continue
            with tarfile.open(fileobj=io.BytesIO(tar.extractfile(member).read()), mode="r:gz") as reader:
                for m in reader:
                    name = m.name.rsplit("/", 1)[-1][:-4]
                    if not m.name.endswith(".wav") or name not in want:
                        continue
                    assert "train/" in m.name, m.name
                    sound = as_samples(reader.extractfile(m).read())
                    if not SECONDS[0] <= len(sound) / RATE <= SECONDS[1]:
                        continue
                    packed = io.BytesIO()
                    soundfile.write(packed, sound, RATE, format="FLAC", subtype="PCM_16")
                    if len(table) % 500 == 0:  # really without loss
                        assert np.array_equal(soundfile.read(io.BytesIO(packed.getvalue()), dtype="int16")[0], sound)
                    out.write(packed.getvalue())
                    table.append({"corpus": "aishell-1", "name": name, "place": place, "bytes": len(packed.getvalue()), "length": len(sound), "text": want[name]})
                    place, seconds = place + table[-1]["bytes"], seconds + len(sound) / RATE
    while stream.read(1 << 20):  # to the last byte, for the sum
        pass
    assert stream.passed == BYTES and stream.sum.hexdigest().startswith(SUM), f"another sum: {stream.sum.hexdigest()}"
    write_json(DATA / "speech" / "more.json", table, indent=None)
    print(json.dumps({"sentences": len(table), "hours": round(seconds / 3600, 2), "GB": round(place / 1e9, 2), "archive": stream.sum.hexdigest()}))


if __name__ == "__main__":
    main()
