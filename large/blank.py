"""Make "nothing said" less likely, inside the file of a small CTC model.

    python -m large.blank IN.onnx OUT.onnx 1

At every step the model gives each character, and "nothing said" (the blank), a value, and the largest one wins. In loud noise the blank wins too often
and characters go missing. For X-ASR the library has a setting that takes a fixed amount from the blank (blank_penalty). For streaming CTC models it has none, so the
amount is taken from the one number in the last layer that belongs to the blank. The file keeps its size, and no program has to change.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

BLANK = 0  # the first line of tokens.txt


def lower(model: onnx.ModelProto, amount: float) -> onnx.ModelProto:
    """The model with the blank's bias lowered. Works only if the last steps are: add a bias, then log-softmax."""
    made_by = {out: node for node in model.graph.node for out in node.output}
    last = made_by[model.graph.output[0].name]
    assert last.op_type == "LogSoftmax", f"the file ends with {last.op_type}"
    add = made_by[last.input[0]]
    assert add.op_type == "Add", f"before the end comes {add.op_type}"
    tables = {t.name: t for t in model.graph.initializer}
    names = [n for n in add.input if n in tables]
    assert len(names) == 1, "one bias is expected"
    users = [n.name for n in model.graph.node if names[0] in n.input]
    assert len(users) == 1, f"the bias is used in {len(users)} places"
    bias = numpy_helper.to_array(tables[names[0]]).copy()
    assert bias.ndim == 1 and bias.dtype == np.float32
    bias[BLANK] -= amount
    tables[names[0]].CopyFrom(numpy_helper.from_array(bias, names[0]))
    return model


def main() -> None:
    source, target, amount = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    assert source != target
    target.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(lower(onnx.load(source), amount), target)
    print(target.name, target.stat().st_size, "bytes, was", source.stat().st_size)


if __name__ == "__main__":
    main()
