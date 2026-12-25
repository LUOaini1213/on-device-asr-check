"""Write docs/sources_v2.md: everything the second version downloads, with licence, size and hash.

    python scripts/sources_page.py --measure   # once after the downloads: hashes of the parts, results/v2/parts.json
    python scripts/sources_page.py             # the page, from the two lists
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tune.paths import DATA, LISTS, RESULTS, ROOT, read_json, write_json  # noqa: E402

PARTS = RESULTS / "parts.json"
RECEIVED = {"points": 612e6, "aishell": 551e6}  # bytes sent by the server, the interrupted first try included


def digest(path: Path, kind: str) -> str:
    h = hashlib.new(kind)
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return f"{kind}:{h.hexdigest()}"


def measure() -> None:
    rows = [{"file": p.name, "from": "CHiME-3 background noise, one of six microphones", "url": "https://zenodo.org/records/23571516",
             "licence": "CC BY 4.0", "bytes": p.stat().st_size, "hash": digest(p, "md5"), "checked": "against the list inside the archive",
             "use": "test noise, street"} for p in sorted((DATA / "chime3").glob("*.wav"))]
    points = read_json(DATA / "slr28" / "points.json")
    rows.append({"file": f"{len(points)} point noises", "from": "SLR28, first part of rirs_noises.zip", "url": "https://www.openslr.org/28/", "licence": "Apache-2.0",
                 "bytes": int(RECEIVED["points"]), "hash": digest(DATA / "slr28" / "points.pcm", "sha256"),
                 "checked": "CRC-32 of every file in the zip; the sum here is ours, over all samples in one file", "use": "training noise"})
    clips = read_json(LISTS / "aishell_test.json")
    rows.append({"file": f"{len(clips)} sentences", "from": "AISHELL-1 test part, copy AudioLLMs/aishell_1_zh_test", "url": "https://huggingface.co/datasets/AudioLLMs/aishell_1_zh_test",
                 "licence": "Apache-2.0 (original)", "bytes": int(RECEIVED["aishell"]), "hash": "sha256 of every sentence in results/v2/lists/aishell_test.json",
                 "checked": "computed here, the source gives none", "use": "forgetting check"})
    write_json(PARTS, rows)


def page() -> str:
    whole, parts = read_json(ROOT / "scripts" / "downloads_v2.json"), read_json(PARTS)
    total = sum(r["bytes"] for r in whole + parts)
    lines = ["# What the second version downloads", "",
             f"Written by `scripts/sources_page.py`. About {total / 1e9:.1f} GB in all, none of it in this repository. The data and model files of the first",
             "version are listed in [`scripts/downloads.json`](../scripts/downloads.json). `scripts/fetch.py --v2` stops when a hash is wrong.", "",
             "| File | Used for | Licence | MB | Hash given by the source |", "|---|---|---|---|---|"]
    for r in whole:
        note = " (computed here, the source gives none)" if r.get("hash_from") else ""
        lines.append(f"| [{r['path'].split('/', 1)[1]}]({r['url']}) | {r['use']} | {r['licence']} | {r['bytes'] / 1e6:.1f} | `{r['hash'][:31]}…`{note} |")
    lines += ["", "Three archives are only read in part, with `scripts/fetch_parts.py`:", "", "| Part | From | Used for | Licence | MB received | Check |", "|---|---|---|---|---|---|"]
    for r in parts:
        lines.append(f"| {r['file']} | [{r['from']}]({r['url']}) | {r['use']} | {r['licence']} | {r['bytes'] / 1e6:.0f} | {r['checked']} |")
    lines += ["", "Notes on licences", "",
              "- **AISHELL-1** is published under the Apache License 2.0; its description also says that the data is free for academic use.",
              "- **FLEURS, DEMAND, CHiME-3 background and the phone wind** (Wind Noise Dataset, Yang, 2022) are CC BY 4.0 and need to be named.",
              "- **RWTH wind** is MIT: Copyright (c) 2014 RWTH Aachen University, Institute of Communication Systems and Data Processing, Christoph Nelke.",
              "- **SLR28** names no author for single sounds; the collection is Apache 2.0.",
              "- **Models:** zipformer-small-streaming (Xiaomi, Next-gen Kaldi) and the 2025 small model are Apache 2.0, X-ASR is Apache 2.0, DPDFNet2 is Apache 2.0, GTCRN is MIT.",
              "- **Code used to train and export:** zipformer 0.1.3 and atdataset 0.2.7, Apache 2.0; ONNX Runtime, MIT; PyTorch, BSD.",
              "- **Weights trained here** start from the Apache 2.0 weights and would be passed on under Apache 2.0, naming FLEURS, AISHELL-1 and the noise sources.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    if "--measure" in sys.argv:
        measure()
    (ROOT / "docs" / "sources_v2.md").write_text(page(), encoding="utf-8", newline="\n")
    print("written; MB in all", round(json.loads(json.dumps(sum(r["bytes"] for r in read_json(ROOT / "scripts" / "downloads_v2.json") + read_json(PARTS)))) / 1e6))
