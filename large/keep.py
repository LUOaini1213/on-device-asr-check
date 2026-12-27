"""The trained weights in a form that is small enough to carry and exact enough to go on with: the change since the start, in 16-bit numbers.

    python -m large.keep pack work/v3/runs/main-1/mixed-1.0.pt work/v3/keep/main-1.pt      # about 300 MB
    python -m large.keep unpack work/v3/keep/main-1.pt work/v3/runs/teacher.pt             # needs the publisher's base file as start

A change is about a thousand times smaller than its weight, so 16 bits lose nothing that matters: the program prints how much.
"""
import sys
from pathlib import Path

import torch

from large.public import START


def pack(path: Path, out: Path) -> None:
    start, now = (torch.load(p, map_location="cpu", weights_only=True)["model"] for p in (START, path))
    change = {k: (v.float() - start[k].float()).half() for k, v in now.items() if not torch.equal(v.float(), start[k].float())}
    back = {k: start[k].float() + change[k].float() if k in change else start[k].float() for k in now}
    far = max(float((back[k] - now[k].float()).abs().max() / (now[k].float().abs().max() + 1e-12)) for k in now)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(change, out)
    print(len(change), "of", len(now), "tables have changed; largest difference after unpacking", f"{far:.1e} of the table;", out.stat().st_size, "bytes")


def unpack(path: Path, out: Path) -> None:
    start, change = torch.load(START, map_location="cpu", weights_only=True)["model"], torch.load(path, map_location="cpu", weights_only=True)
    torch.save({"model": {k: v.float() + change[k].float() if k in change else v.float() for k, v in start.items()}}, out)
    print("written", out)


if __name__ == "__main__":
    {"pack": pack, "unpack": unpack}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
