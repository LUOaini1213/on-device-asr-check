"""Turn weights into files a phone can run: ONNX with fixed parts computed beforehand, then 8 and 4 bits.

    python -m tune.export WEIGHTS.pt NAME --chunk 32                 # NAME-640.onnx in ASR_WORK/models/own
    python -m tune.export WEIGHTS.pt NAME --chunk 16 --compress      # and the three small files beside it
    python -m tune.export --average pass-5.pt pass-6.pt --to mean.pt # mean of the weights of some passes

chunk 32 is a step of 640 ms, chunk 16 one of 320 ms. The export itself is the one of the zipformer package.
"""
import argparse
import logging
from pathlib import Path

import numpy as np

from tune.paths import MODELS

OWN = MODELS / "own"
KINDS = ("int8", "int8-channel", "int8-repaired", "4bit")
BLOCK = 32


def average(paths: list[Path], to: Path) -> None:
    import torch

    from tune.model import weights

    states = [weights(p) for p in paths]
    torch.save({"model": {k: sum(s[k].double() for s in states).div(len(states)).to(states[0][k].dtype) for k in states[0]}}, to)


def export(path: Path, out: Path, chunk: int, folded: bool = True) -> None:
    """The streaming model as ONNX."""
    from tune.model import streaming
    from zipformer.bin.export import export_streaming_encoder_onnx, get_streaming_meta_data

    logging.getLogger().setLevel(logging.ERROR)
    model = streaming(path, chunk)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".raw")
    export_streaming_encoder_onnx(model, str(raw), opset_version=13, feature_dim=80, dynamic_batch=True, use_external_data=False,
                                  output_name="log_probs", meta_data=get_streaming_meta_data(model, "streaming ctc zipformer2"))
    if folded:
        fold(raw, out)
        raw.unlink()
    else:
        raw.replace(out)


def fold(source: Path, out: Path) -> None:
    """Compute everything that does not depend on the sound now, once, and keep the notes sherpa-onnx reads."""
    import onnx
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(out)
    options.log_severity_level = 3
    onnxruntime.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    notes = {p.key: p.value for p in onnx.load(str(source)).metadata_props}
    model = onnx.load(str(out))
    del model.metadata_props[:]
    onnx.helper.set_model_props(model, notes)
    onnx.save(model, str(out))


def last_table(model) -> tuple[str, str]:
    """The multiplication that turns sound into characters: its node and its table."""
    held = {t.name for t in model.graph.initializer}
    node = [n for n in model.graph.node if n.op_type == "MatMul" and n.input[1] in held][-1]
    assert "ctc_output" in node.name, node.name
    return node.name, node.input[1]


def centre(table: np.ndarray) -> np.ndarray:
    """Take away what all characters have in common. Softmax only sees differences, so the output stays the same."""
    return table - table.mean(axis=1, keepdims=True)


def in_blocks(model, bits: int, only: set[str]):
    """Each run of 32 weights gets its own scale. All other tables are left as they are."""
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    others = [n.name for n in model.graph.node if n.op_type == "MatMul" and n.name not in only]
    quantiser = MatMulNBitsQuantizer(model, bits=bits, block_size=BLOCK, is_symmetric=True, accuracy_level=4, nodes_to_exclude=others)
    quantiser.process()
    return quantiser.model.model


def compress(source: Path, kind: str, out: Path) -> None:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    logging.disable(logging.INFO)
    settings = dict(op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
    if kind in ("int8", "int8-channel"):
        quantize_dynamic(str(source), str(out), per_channel=kind == "int8-channel", **settings)
        return
    model = onnx.load(str(source))
    node, table = last_table(model)
    for tensor in model.graph.initializer:
        if tensor.name == table:
            tensor.CopyFrom(onnx.numpy_helper.from_array(centre(onnx.numpy_helper.to_array(tensor)), table))
    if kind == "4bit":
        held = {t.name for t in model.graph.initializer}
        model = in_blocks(model, 4, {n.name for n in model.graph.node if n.op_type == "MatMul" and n.input[1] in held and n.name != node})
    else:
        middle = out.with_suffix(".part")
        onnx.save(model, str(middle))
        quantize_dynamic(str(middle), str(out), nodes_to_exclude=[node], **settings)
        middle.unlink()
        model = onnx.load(str(out))
    onnx.save(in_blocks(model, 8, {node}), str(out))


def megabytes(path: Path) -> float:
    return path.stat().st_size / 1e6


def where_the_bytes_are(path: Path) -> dict[str, float]:
    """Megabytes of fixed numbers by type, to show what the compression leaves alone."""
    import onnx

    out: dict[str, float] = {}
    for tensor in onnx.load(str(path)).graph.initializer:
        kind = onnx.TensorProto.DataType.Name(tensor.data_type)
        out[kind] = out.get(kind, 0) + onnx.numpy_helper.to_array(tensor).nbytes / 1e6
    return {k: round(v, 2) for k, v in sorted(out.items(), key=lambda kv: -kv[1]) if v > 0.005}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path, nargs="?")
    parser.add_argument("name", nargs="?")
    parser.add_argument("--chunk", type=int, choices=(32, 16), default=32)
    parser.add_argument("--compress", action="store_true")
    parser.add_argument("--average", type=Path, nargs="+")
    parser.add_argument("--to", type=Path)
    args = parser.parse_args()
    if args.average:
        average(args.average, args.to)
        return
    out = OWN / f"{args.name}-{args.chunk * 20}.onnx"
    export(args.weights, out, args.chunk)
    print(out.name, round(megabytes(out), 1), "MB", where_the_bytes_are(out), flush=True)
    for kind in KINDS if args.compress else ():
        small = out.with_name(f"{out.stem}.{kind}.onnx")
        compress(out, kind, small)
        print(small.name, round(megabytes(small), 1), "MB", where_the_bytes_are(small), flush=True)


if __name__ == "__main__":
    main()
