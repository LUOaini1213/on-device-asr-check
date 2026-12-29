"""A small copy of a run, to go on from on another machine.

The change of every weight since the start is stored in 8 bits, one scale for each row: about 160 MB instead of 2.5 GB. The state of the
optimiser is not in it; after a move the rate therefore climbs again from low.

    python -m large.carry split run/carry.pt out 9    # pieces of 9 MB
    python -m large.carry join out run/carry.pt
"""
import hashlib
import json
import sys
from pathlib import Path

import torch


def pack(now: dict, start: dict) -> dict:
    out = {}
    for name, value in now.items():
        change = (value.detach().float().cpu() - start[name].float())
        rows = change.reshape(change.shape[0], -1) if change.dim() > 1 else change.reshape(1, -1)
        scale = rows.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / 127
        out[name] = ((rows / scale).round().to(torch.int8), scale)
    return out


def unpack(packed: dict, start: dict) -> dict:
    return {name: start[name].float() + (rows.float() * scale).reshape(start[name].shape) for name, (rows, scale) in packed.items()}


def split(path: Path, folder: Path, megabytes: int) -> None:
    data = path.read_bytes()
    folder.mkdir(parents=True, exist_ok=True)
    size = megabytes * 1_000_000
    names = []
    for k in range(0, len(data), size):
        names.append(f"{path.stem}-{k // size:03d}.bin")
        (folder / names[-1]).write_bytes(data[k:k + size])
    (folder / f"{path.stem}.json").write_text(json.dumps({"files": names, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}))
    print(len(names), "pieces", len(data), hashlib.sha256(data).hexdigest())


def join(folder: Path, path: Path) -> None:
    table = json.loads((folder / f"{path.stem}.json").read_text())
    data = b"".join((folder / n).read_bytes() for n in table["files"])
    assert len(data) == table["bytes"] and hashlib.sha256(data).hexdigest() == table["sha256"], "the pieces do not give the file"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print("joined", len(data))


if __name__ == "__main__":
    if sys.argv[1] == "split":
        split(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    else:
        join(Path(sys.argv[2]), Path(sys.argv[3]))
