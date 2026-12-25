"""Read the weights of the 2026 model out of its published ONNX file.

    python -m tune.recover        # writes ASR_WORK/models/small2026/from_onnx.pt

The publisher's PyTorch file (model.pt) holds another state of the training than the ONNX files beside it: no weight is
the same. To start from the model that people really download, its numbers are taken from the ONNX file. The names of
two thirds of the weights are lost there. So model.pt is exported in the same way first. The two files then have the
same tables in the same places, and each nameless table gets the name of its twin.
"""
import numpy as np
import torch

from tune.export import export
from tune.model import ONNX, PUBLISHED, START, weights
from tune.paths import MODELS

OTHER = MODELS / "small2026" / "model.pt"


def tables(path) -> list[tuple[str, np.ndarray]]:
    import onnx

    return [(t.name, onnx.numpy_helper.to_array(t)) for t in onnx.load(str(path)).graph.initializer]


def recover(twin: list, published: list, state: dict) -> tuple[dict, dict]:
    """New values for the names in state. twin was exported from state, so its values say which table is which."""
    assert len(twin) == len(published) and all(a.shape == b.shape for (_, a), (_, b) in zip(twin, published))
    by_shape: dict = {}
    for name, value in state.items():
        by_shape.setdefault(tuple(value.shape), []).append(name)
    out, how = {}, {"named": 0, "turned": 0, "edge pairs": 0, "shares": 0}
    for (name, mine), (_, theirs) in zip(twin, published):
        if name in state:
            assert np.array_equal(mine, state[name].numpy())
            out[name], how["named"] = theirs, how["named"] + 1
            continue
        turned = [n for n in by_shape.get(mine.shape[::-1], ()) if mine.ndim == 2 and np.array_equal(state[n].numpy().T, mine)]
        if turned:  # tables of a multiplication are stored on their side
            assert len(turned) == 1
            out[turned[0]], how["turned"] = theirs.T, how["turned"] + 1
            continue
        pairs = [(n, k) for n in by_shape.get((2, *mine.shape), ()) for k in (0, 1) if np.array_equal(state[n][k].numpy(), mine)]
        if pairs:  # left and right edge of a step, two halves of one weight
            assert len(pairs) == 1
            n, k = pairs[0]
            out.setdefault(n, np.zeros((2, *mine.shape), dtype=np.float32))[k] = theirs
            how["edge pairs"] += 1
            continue
        flat = mine.reshape(-1)
        shares = [n for n in by_shape.get((len(flat),), ()) if np.allclose(torch.softmax(state[n], 0).numpy(), flat, atol=1e-7)]
        assert len(shares) == 1, f"no name for {name} {mine.shape}"
        out[shares[0]], how["shares"] = np.log(theirs.reshape(-1)), how["shares"] + 1  # the shares were worked out beforehand
    return out, how


def main() -> None:
    state = {k: v for k, v in weights(OTHER).items() if k.split(".")[0] in ("encoder", "encoder_embed", "ctc_output")}
    twin = MODELS / "small2026" / "twin.onnx"
    export(OTHER, twin, 32, folded=False)
    found, how = recover(tables(twin), tables(ONNX[START]), state)
    twin.unlink()
    missing = sorted(set(state) - set(found))
    assert all(k.endswith("layers.0.bypass_scale") or k.endswith("layers.1.bypass_scale") for k in missing), missing
    same = sum(np.array_equal(found[k], state[k].numpy()) for k in found)
    torch.save({"model": {k: torch.from_numpy(np.array(found[k], dtype=np.float32)) if k in found else state[k] for k in state}}, PUBLISHED[START])
    print(how, "| weights the export never uses, taken from model.pt:", len(missing), "| equal in both files:", same, "of", len(found))


if __name__ == "__main__":
    main()
