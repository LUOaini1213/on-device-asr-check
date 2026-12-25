"""Take only the parts we need out of three large public archives, without downloading them whole.

    python scripts/fetch_parts.py street     # CHiME-3 background: the street recordings, one of six microphones
    python scripts/fetch_parts.py points     # SLR28: the 843 point noises, without the room responses
    python scripts/fetch_parts.py aishell    # AISHELL-1 test: 500 sentences drawn with a fixed seed

The server sends a piece of a file when asked for a range of bytes. Street recordings are checked against the
MD5 sums inside the archive, point noises against the CRC-32 sums inside the zip file. The AISHELL copy has no
sum for a single sentence, so our own SHA-256 sums are kept with the list.
"""
import hashlib
import io
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tune.paths import DATA, LISTS, write_json  # noqa: E402

AGENT = "Mozilla/5.0 (compatible; python-urllib)"
SEED = 20261229
CHIME = "https://zenodo.org/records/23571516/files/CHiME3-backgrounds.tar.part-aa{}?download=1"
CHIME_PART = 1 << 30
MICROPHONE = "CH5"  # at the lower edge of the tablet, facing the person
SLR28 = "https://www.openslr.org/resources/28/rirs_noises.zip"
AISHELL = "https://huggingface.co/datasets/AudioLLMs/aishell_1_zh_test/resolve/main/data/test-0000{}-of-00003.parquet"


class Remote(io.RawIOBase):
    """A file on a server that can be read from any place."""

    def __init__(self, url: str):
        self.url, self.place, self.received = url, 0, 0
        with self._first_try() as reply:
            self.size = int(reply.headers["Content-Range"].split("/")[1])

    def _ask(self, first: int, last: int):
        return urllib.request.urlopen(urllib.request.Request(
            self.url, headers={"User-Agent": AGENT, "Range": f"bytes={first}-{last}"}), timeout=60)

    def _first_try(self):
        for attempt in range(8):
            try:
                return self._ask(0, 0)
            except OSError:
                if attempt == 7:
                    raise
                time.sleep(4 * 2**attempt)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.place

    def seek(self, offset, whence=0):
        self.place = offset + (0, self.place, self.size)[whence]
        return self.place

    def readinto(self, buffer) -> int:
        want = min(len(buffer), self.size - self.place)
        if want <= 0:
            return 0
        for attempt in range(8):
            try:
                with self._ask(self.place, self.place + want - 1) as reply:
                    data = reply.read()
                break
            except OSError:  # also "503 busy"; wait longer each time
                if attempt == 7:
                    raise
                time.sleep(4 * 2**attempt)
        buffer[:len(data)] = data
        self.place += len(data)
        self.received += len(data)
        return len(data)


def street() -> None:
    """Walk through the tar file from header to header and fetch the street recordings of one microphone."""
    parts = [Remote(CHIME.format(letter)) for letter in "abcdef"]
    total = sum(p.size for p in parts)

    def take(place: int, count: int) -> bytes:
        out = b""
        while count and place < total:
            part = parts[place // CHIME_PART]
            part.seek(place % CHIME_PART)
            block = part.read(min(count, part.size - place % CHIME_PART, 1 << 22))
            out, place, count = out + block, place + len(block), count - len(block)
        return out

    sums, place = {}, 0
    folder = DATA / "chime3"
    folder.mkdir(parents=True, exist_ok=True)
    while place < total:
        header = take(place, 512)
        if not header.strip(b"\0"):
            break
        name = header[:100].strip(b"\0").decode().rsplit("/", 1)[-1]
        size = int(header[124:136].strip(b"\0 ") or b"0", 8)
        plain = header[156:157] == b"0" and not name.startswith("._")  # not one of the helper entries macOS adds
        if plain and name == "checksums.md5":
            sums = {line.split()[-1].rsplit("/", 1)[-1]: line.split()[0]
                    for line in take(place + 512, size).decode().splitlines() if line.strip()}
        if plain and name.endswith(f"STR.{MICROPHONE}.wav") and not (folder / name).exists():
            data = take(place + 512, size)
            got = hashlib.md5(data).hexdigest()
            assert got == sums[name], f"{name}: {got}"
            (folder / name).write_bytes(data)
            print(name, size, "md5 ok", flush=True)
        if sums and all((folder / n).exists() for n in sums if n.endswith(f"STR.{MICROPHONE}.wav")):
            break
        place += 512 + (size + 511) // 512 * 512
    print("received", round(sum(p.received for p in parts) / 1e6), "MB")


def points() -> None:
    """All point noises in one file of 16-bit samples, with a table of where each one starts."""
    remote = Remote(SLR28)
    folder = DATA / "slr28"
    folder.mkdir(parents=True, exist_ok=True)
    table, place, path = [], 0, folder / "points.pcm"
    with zipfile.ZipFile(io.BufferedReader(remote, 1 << 24)) as z, path.open("r+b" if path.exists() else "wb") as out:
        inside = [i for i in z.infolist() if "pointsource_noises/" in i.filename and i.filename.endswith(".wav")]
        there = path.stat().st_size // 2  # samples left by an interrupted run; whole noises of it are kept
        for item in sorted(inside, key=lambda i: i.header_offset):
            length = (item.file_size - 44) // 2
            if place + length > there:
                rate, data = wavfile.read(io.BytesIO(z.read(item)))  # read() stops on a wrong CRC-32
                assert rate == 16000 and data.dtype == np.int16 and data.shape == (length,), (item.filename, rate, data.shape)
                out.seek(2 * place)
                out.write(data.tobytes())
            table.append([item.filename.rsplit("/", 1)[-1][:-4], place, length])
            place += length
    (folder / "points.json").write_text(json.dumps(table), encoding="utf-8")
    print(len(table), "noises,", round(place / 16000 / 3600, 2), "h; received", round(remote.received / 1e6), "MB")


def aishell() -> None:
    """Every second block of 100 sentences, then 500 sentences out of those blocks."""
    import pyarrow.parquet as pq

    files = [pq.ParquetFile(io.BufferedReader(Remote(AISHELL.format(k)), 1 << 20)) for k in range(3)]
    blocks = [(k, g) for k, f in enumerate(files) for g in range(f.metadata.num_row_groups)][::2]
    rows = [(k, g, r) for k, g in blocks for r in range(files[k].metadata.row_group(g).num_rows)]
    chosen = sorted(rows[i] for i in np.random.default_rng(SEED).permutation(len(rows))[:500])
    speakers = {}
    for line in (DATA / "aishell" / "aishell_transcript_v0.8.txt").read_text(encoding="utf-8").splitlines():
        name, text = line.split(maxsplit=1)
        if int(name[7:11]) >= 764:
            speakers.setdefault(text.replace(" ", ""), []).append(name[6:11])
    folder = DATA / "aishell" / "test"
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for k, g in blocks:
        mine = [r for kk, gg, r in chosen if (kk, gg) == (k, g)]
        if not mine:
            continue
        table = files[k].read_row_group(g, columns=["context.bytes", "answer"]).take(mine).to_pylist()
        for r, row in zip(mine, table):
            data = row["context"]["bytes"]
            name = f"aishell-{len(out):03d}"
            rate, sound = wavfile.read(io.BytesIO(data))
            assert rate == 16000 and sound.ndim == 1
            (folder / f"{name}.wav").write_bytes(data)
            out.append({"clip": name, "place": [k, g, r], "reference": row["answer"], "seconds": round(len(sound) / rate, 2),
                        "speaker": (speakers.get(row["answer"].replace(" ", "")) or ["?"])[0],
                        "sha256": hashlib.sha256(data).hexdigest()})
        print(k, g, len(out), flush=True)
    write_json(LISTS / "aishell_test.json", out)
    print(len(out), "sentences,", len({c["speaker"] for c in out}), "readers")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        {"street": street, "points": points, "aishell": aishell}[name]()
