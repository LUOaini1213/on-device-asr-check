"""Which part of the repair makes the 8-bit file good again? Asked on the tuning sentences, never on the test.

    python scripts/last_table.py     # about ten minutes; writes results/v2/last_table.json

The 32-bit file of the trained model is used. Its last table is rounded to 8 bits in four ways and all its other tables
are compressed as usual. Two sets of recordings: no noise added, and strong metro noise.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asrcheck.mixing import add_noise, noise_track  # noqa: E402
from asrcheck.scoring import count  # noqa: E402
from asrcheck.textnorm import normalise  # noqa: E402
from tune import noises  # noqa: E402
from tune.export import BLOCK, OWN, centre, last_table  # noqa: E402
from tune.listen import TOKENS, Streaming, references  # noqa: E402
from tune.paths import RESULTS, write_json  # noqa: E402


def one_scale(table: np.ndarray) -> np.ndarray:
    step = np.abs(table).max() / 127
    return np.round(table / step) * step


def a_scale_for_every_block(table: np.ndarray) -> np.ndarray:
    parts = table.reshape(-1, BLOCK, table.shape[1])
    step = np.maximum(np.abs(parts).max(axis=1, keepdims=True) / 127, 1e-12)
    return (np.round(parts / step) * step).reshape(table.shape)


def as_stored(sound: np.ndarray) -> np.ndarray:
    return np.round(np.clip(sound, -1, 1) * 32767).astype(np.int16) / 32768


def recordings() -> dict[str, dict[str, np.ndarray]]:
    voices, (low, high) = noises.speech("tuning"), (noises.RATE * s for s in noises.METRO_SECONDS["tuning"])
    track, out = noise_track("TMETRO")[low:high], {"quiet": {}, "metro_strong": {}}
    for clip, voice in voices.items():
        rng = np.random.default_rng([noises.SEED, 1, int(clip.split("-")[1]), len("tuning")])  # as in tune.noises.mix
        rng.integers(1)
        start = int(rng.integers(len(track) - len(voice)))
        out["quiet"][clip] = as_stored(voice)
        out["metro_strong"][clip] = as_stored(add_noise(voice.astype(np.float64), track[start:start + len(voice)], -5)[0])
    return out


def main() -> None:
    model = onnx.load(str(OWN / "noisy-640.onnx"))
    node, name = last_table(model)
    tensor = next(t for t in model.graph.initializer if t.name == name)
    table = onnx.numpy_helper.to_array(tensor).copy()
    middle, said, sounds = centre(table), references("tuning"), recordings()
    ways = {"32-bit": table, "one scale": one_scale(table), "one scale, common part taken away": one_scale(middle),
            "a scale for every 32": a_scale_for_every_block(table), "a scale for every 32, common part taken away": a_scale_for_every_block(middle)}
    out = {"model": "noisy-640.onnx", "sentences": len(sounds["quiet"]), "table": {
        "largest": float(np.abs(table).max()), "largest_without_common_part": float(np.abs(middle).max()), "spread_without_common_part": float(middle.std())}, "rates": {}}
    with tempfile.TemporaryDirectory() as folder:
        part, small = Path(folder) / "part.onnx", Path(folder) / "small.onnx"
        for way, values in ways.items():
            tensor.CopyFrom(onnx.numpy_helper.from_array(values.astype(np.float32), name))
            onnx.save(model, str(part))
            quantize_dynamic(str(part), str(small), nodes_to_exclude=[node], op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
            engine = Streaming("ctc", small, TOKENS)
            out["rates"][way] = {}
            for condition, clips in sounds.items():
                wrong = sum(count(said[c], normalise(engine.transcribe(s)["text"]))["errors"] for c, s in clips.items())
                out["rates"][way][condition] = round(wrong / sum(len(said[c]) for c in clips), 5)
            print(way, out["rates"][way], flush=True)
            del engine
    write_json(RESULTS / "last_table.json", out)


if __name__ == "__main__":
    main()
