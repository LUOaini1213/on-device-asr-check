"""Download the public models, recordings and noise used here, and check every file.

Nothing downloaded by this script is committed. Files are pinned to a revision and a hash,
so a later change on the server is caught instead of silently used.

    python scripts/fetch.py            # everything of the first version (about 2 GB)
    python scripts/fetch.py models     # only names that contain "models"
    python scripts/fetch.py --v2       # what the second version adds; files go to ASR_WORK if that is set
"""
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "scripts" / "downloads.json"
LOCK_V2 = ROOT / "scripts" / "downloads_v2.json"
AGENT = {"User-Agent": "Mozilla/5.0 (compatible; python-urllib)"}


def digest(path: Path, kind: str) -> str:
    """The hash the source gives. Small files on Hugging Face only have git's own: sha1 over length and content."""
    h = hashlib.new(kind.removeprefix("git-"))
    if kind.startswith("git-"):
        h.update(b"blob %d\0" % path.stat().st_size)
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch(item: dict, base: Path = ROOT) -> None:
    out = base / item["path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    kind, want = item["hash"].split(":")
    if out.exists() and out.stat().st_size == item["bytes"] and digest(out, kind) == want:
        print("ok      ", item["path"], flush=True)
        return
    part = out.with_suffix(out.suffix + ".part")
    for attempt in range(8):
        have = part.stat().st_size if part.exists() else 0
        if have >= item["bytes"]:
            break
        headers = dict(AGENT, **({"Range": f"bytes={have}-"} if have else {}))
        try:
            with urllib.request.urlopen(urllib.request.Request(item["url"], headers=headers), timeout=60) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with part.open(mode) as f:
                    while block := r.read(1 << 18):
                        f.write(block)
        except OSError as error:
            print(f"retry {attempt + 1}: {error}", flush=True)
    got = digest(part, kind)
    if got != want:
        part.unlink()
        raise SystemExit(f"hash mismatch for {item['path']}: {got}")
    part.replace(out)
    print("fetched ", item["path"], flush=True)


if __name__ == "__main__":
    second = "--v2" in sys.argv
    wanted = [a for a in sys.argv[1:] if a != "--v2"]
    base = Path(os.environ.get("ASR_WORK", ROOT)) if second else ROOT
    for entry in json.loads((LOCK_V2 if second else LOCK).read_text(encoding="utf-8")):
        if not wanted or any(w in entry["path"] for w in wanted):
            fetch(entry, base)
