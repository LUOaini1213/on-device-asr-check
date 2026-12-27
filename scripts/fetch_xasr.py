"""The publisher's code for X-ASR at a fixed commit, only the files that are needed (Apache 2.0). They go to ASR_WORK/code/xasr.

    python scripts/fetch_xasr.py
"""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tune.paths import ROOT, WORK, read_json, write_json  # noqa: E402

COMMIT = "838297cd47fed858e6cf72eaf5a52f948a3edd73"
BASE = f"https://raw.githubusercontent.com/Gilgamesh-J/X-ASR/{COMMIT}/"
FILES = ["LICENSE"] + [f"X-ASR-zh-en/zipformer/{n}" for n in (
    "asr_datamodule.py", "beam_search.py", "decoder.py", "encoder_interface.py", "export-onnx-streaming.py", "joiner.py", "model.py",
    "multi_dataset.py", "optim.py", "scaling.py", "scaling_converter.py", "subsampling.py", "train.py", "zipformer.py",
    "data/lang_5000/bpe.model", "data/lang_5000/tokens.txt")]
SUMS = ROOT / "scripts" / "xasr_code.json"


def fetch(url: str) -> bytes:
    for attempt in range(8):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; python-urllib)"})
            return urllib.request.urlopen(request, timeout=60).read()
        except OSError:  # "503 busy" as well
            if attempt == 7:
                raise
            time.sleep(3 * 2**attempt)


def main() -> None:
    known, got = read_json(SUMS) if SUMS.exists() else {}, {}
    for name in FILES:
        data = fetch(BASE + name)
        got[name] = hashlib.sha256(data).hexdigest()
        assert not known or known[name] == got[name], f"{name} has changed"
        out = WORK / "code" / "xasr" / name.replace("X-ASR-zh-en/", "").replace("zipformer/data/", "data/")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    if not known:
        write_json(SUMS, got)
    print(len(got), "files of commit", COMMIT[:8], json.dumps({"checked": bool(known)}))


if __name__ == "__main__":
    main()
