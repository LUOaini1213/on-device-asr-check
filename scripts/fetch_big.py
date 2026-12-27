"""A large OpenSLR archive in many pieces at once, from its official mirrors.

    python scripts/fetch_big.py 33/data_aishell.tgz C:/some/data_aishell.tgz 15582913665
"""
import hashlib
import json
import os
import queue
import sys
import threading
import time
import urllib.request
from pathlib import Path

HOSTS = ("https://openslr.elda.org", "https://openslr.elda.org", "https://openslr.elda.org", "https://openslr.trmal.net", "https://www.openslr.org")
PIECE = 32_000_000
THREADS = 10


def main(name: str, path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    done_path = path.with_name(path.name + ".pieces")
    done = set(json.loads(done_path.read_text())) if done_path.exists() and path.exists() else set()
    if path.exists() and not done_path.exists() and path.stat().st_size == size:
        print("already there", path.name)
        return
    done_path.write_text(json.dumps(sorted(done)))  # as long as this file is there, the archive is not complete
    with path.open("r+b" if done else "wb") as f:
        f.truncate(size)
    todo: queue.Queue = queue.Queue()
    for start in range(0, size, PIECE):
        if start not in done:
            todo.put(start)
    lock, began = threading.Lock(), time.time()

    def work(number: int) -> None:
        turn = number
        while True:
            try:
                start = todo.get_nowait()
            except queue.Empty:
                return
            last = min(start + PIECE, size) - 1
            while True:
                url = f"{HOSTS[turn % len(HOSTS)]}/resources/{name}"
                try:
                    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; python-urllib)", "Range": f"bytes={start}-{last}"})
                    with urllib.request.urlopen(request, timeout=60) as reply:
                        assert reply.status == 206 and reply.headers["Content-Range"].endswith(f"/{size}"), "another file"
                        data = reply.read()
                    if len(data) == last - start + 1:
                        break
                except OSError:
                    time.sleep(3)
                turn += 1
            with lock, path.open("r+b") as f:
                f.seek(start)
                f.write(data)
                done.add(start)
                done_path.write_text(json.dumps(sorted(done)))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(THREADS)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(20)
        print(f"{path.name}: {len(done) * PIECE / 1e9:.1f} of {size / 1e9:.1f} GB after {time.time() - began:.0f} s", flush=True)
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    os.remove(done_path)
    print(path.name, "sha256", h.hexdigest(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]))
