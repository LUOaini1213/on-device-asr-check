"""The sounds of the closed test, and nothing else (docs/design.md, section 44).

    python scripts/fetch_closed.py speech     # reads the THCHS-30 archive once from the net and keeps only the 250 sentences of results/v3/lists/test.json
    python scripts/fetch_closed.py places     # CHiME-3 background: pedestrian areas and buses, one of six microphones

The archive of 6.5 GB is never written to the disk. Every sentence is checked against the SHA-256 sum that was kept when the list was drawn; the site
gives no sum for the archive, so ours is printed and kept. The noise recordings are checked against the MD5 list inside their archive.
Both stop when less than 12 GB of the disk are free.
"""
import hashlib
import io
import json
import shutil
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_parts import CHIME, CHIME_PART, MICROPHONE, Remote  # noqa: E402

from large.sets import CLOSED_CHIME, LISTS  # noqa: E402
from tune.paths import DATA, read_json, write_json  # noqa: E402

HOSTS = ("https://openslr.elda.org", "https://www.openslr.org", "https://openslr.trmal.net")
NAME = "/resources/18/data_thchs30.tgz"
PIECE, AHEAD = 16_000_000, 4
LEAST_FREE = 12_000_000_000
RATE = 16000


def room() -> None:
    free = shutil.disk_usage(DATA).free
    if free < LEAST_FREE:
        sys.exit(f"stopped: only {free / 1e9:.1f} GB of the disk are free")


def ask(url: str, first: int, last: int):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; python-urllib)", "Range": f"bytes={first}-{last}"}), timeout=60)


class Stream(io.RawIOBase):
    """A file on the net, read from the front to the end once, a few pieces ahead. Nothing is written."""

    def __init__(self, sizes: dict[str, int]):
        self.size, self.sizes = next(iter(sizes.values())), sizes
        self.pool, self.waiting, self.next, self.rest = ThreadPoolExecutor(AHEAD), [], 0, b""
        self.sum, self.passed, self.began = hashlib.sha256(), 0, time.time()

    def piece(self, start: int) -> bytes:
        last = min(start + PIECE, self.size) - 1
        for turn in range(60):
            try:
                with ask(list(self.sizes)[turn % len(self.sizes)] + NAME, start, last) as reply:
                    data = reply.read()
                if len(data) == last - start + 1:
                    return data
            except OSError:
                time.sleep(min(30, 2 + turn))
        raise OSError(f"no answer for the piece at {start}")

    def readable(self) -> bool:
        return True

    def readinto(self, target) -> int:
        if not self.rest:
            while len(self.waiting) < AHEAD and self.next < self.size:
                self.waiting.append(self.pool.submit(self.piece, self.next))
                self.next += PIECE
            if not self.waiting:
                return 0
            self.rest = self.waiting.pop(0).result()
            self.sum.update(self.rest)
            self.passed += len(self.rest)
            room()
            if self.passed // PIECE % 25 == 0:
                print(f"{self.passed / 1e9:.1f} of {self.size / 1e9:.1f} GB, {self.passed / 1e6 / (time.time() - self.began):.0f} MB per second, "
                      f"{shutil.disk_usage(DATA).free / 1e9:.1f} GB of the disk free", flush=True)
        count = min(len(target), len(self.rest))
        target[:count], self.rest = self.rest[:count], self.rest[count:]
        return count


def speech() -> None:
    folder, wanted = DATA / "thchs30" / "test", {r["file"]: r for r in read_json(LISTS / "test.json")}
    folder.mkdir(parents=True, exist_ok=True)
    room()
    sizes = {}
    for host in HOSTS:
        try:
            with ask(host + NAME, 0, 0) as reply:
                sizes[host] = int(reply.headers["Content-Range"].split("/")[1])
        except OSError as error:
            print(host, "does not answer:", error)
    print("size of the archive by mirror:", sizes, flush=True)
    assert sizes and len(set(sizes.values())) == 1, "the mirrors hold different files"
    stream, found = Stream(sizes), set()
    with tarfile.open(fileobj=io.BufferedReader(stream, 1 << 20), mode="r|gz") as tar:
        for member in tar:
            name = member.name.rsplit("/", 1)[-1]
            key = name.removesuffix(".wav").removesuffix(".wav.trn")
            if "/data/" not in member.name or not member.isfile() or key not in wanted:
                continue
            data, row = tar.extractfile(member).read(), wanted[key]
            if name.endswith(".trn"):
                assert data.decode("utf-8").splitlines()[0].replace(" ", "") == row["reference"], f"{key}: another text"
                continue
            rate, sound = wavfile.read(io.BytesIO(data))
            assert rate == RATE and sound.dtype == np.int16 and hashlib.sha256(sound.tobytes()).hexdigest()[:16] == row["sha256"], f"{key}: another sound"
            wavfile.write(folder / f"{row['clip']}.wav", RATE, sound)
            found.add(key)
    while stream.read(1 << 20):  # to the last byte, for the sum
        pass
    assert found == set(wanted), f"{len(wanted) - len(found)} sentences are missing"
    assert stream.passed == stream.size
    write_json(LISTS / "closed_sources.json", {"archive": NAME, "bytes": stream.size, "sha256": stream.sum.hexdigest(), "sentences": len(found)})
    print(len(found), "sentences, every sum as in the list; archive sha256", stream.sum.hexdigest())


def places() -> None:
    parts, place, sums = [Remote(CHIME.format(letter)) for letter in "abcdef"], 0, {}
    total, folder, wanted = sum(p.size for p in parts), DATA / "chime3", {f"{stem}.{MICROPHONE}.wav" for stem in CLOSED_CHIME}
    folder.mkdir(parents=True, exist_ok=True)

    def take(start: int, count: int) -> bytes:
        out = b""
        while len(out) < count:
            part = parts[(start + len(out)) // CHIME_PART]
            part.seek((start + len(out)) % CHIME_PART)
            block = part.read(min(count - len(out), part.size - (start + len(out)) % CHIME_PART, 1 << 22))
            assert block, "the archive ends too early"
            out += block
        return out

    while place < total and not (sums and all((folder / n).exists() for n in wanted)):
        header = take(place, 512)
        if not header.strip(b"\0"):
            break
        name, size = header[:100].strip(b"\0").decode().rsplit("/", 1)[-1], int(header[124:136].strip(b"\0 ") or b"0", 8)
        if header[156:157] == b"0" and name == "checksums.md5":
            sums = {line.split()[-1].rsplit("/", 1)[-1]: line.split()[0] for line in take(place + 512, size).decode().splitlines() if line.strip()}
        elif header[156:157] == b"0" and name in wanted and not (folder / name).exists():
            room()
            (folder / name).write_bytes(take(place + 512, size))
            print(name, size, flush=True)
        place += 512 + (size + 511) // 512 * 512
    got = {n: hashlib.md5((folder / n).read_bytes()).hexdigest() for n in sorted(wanted)}
    wrong = [n for n, s in got.items() if sums.get(n) != s]
    assert sums and not wrong, f"another sum than in the archive's list: {wrong}"
    write_json(LISTS / "closed_noise.json", [{"file": n, "bytes": (folder / n).stat().st_size, "md5": s} for n, s in got.items()])
    print(len(got), "noise recordings, every MD5 sum as in the archive's list")


if __name__ == "__main__":
    {"speech": speech, "places": places}[sys.argv[1]]()
