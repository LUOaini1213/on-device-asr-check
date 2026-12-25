"""Facts taken once from the audio and the model files, so that scoring later needs neither.

    python -m asrcheck.sound     # writes results/sound.json
"""
import collections
import json

import numpy as np

from asrcheck.engines import FILES, MODELS, file_sizes
from asrcheck.loudness import voice_above_background, voice_span
from asrcheck.mixing import CONDITIONS, read, speech_power
from asrcheck.sampling import AUDIO, CLIPS, ROOT, eligible, read_table


def is_position_table(values: np.ndarray) -> bool:
    """Sines and cosines in turn, a fixed ruler for the place in the sentence. Nothing in it was trained."""
    if values.ndim != 3 or values.shape[1] < 1000 or values.shape[2] % 2:
        return False
    return bool(np.allclose(values[..., 0::2] ** 2 + values[..., 1::2] ** 2, 1, atol=1e-3))


def table_bytes(path) -> dict[str, int]:
    """What the number tables inside one compressed file take up, by kind."""
    import onnx

    graph = onnx.load(path).graph
    users = collections.defaultdict(set)
    for node in graph.node:
        for name in node.input:
            users[name].add(node.op_type)
    out = {"eight_bit": 0, "convolution": 0, "positions": 0, "other": 0}
    for table in graph.initializer:
        if table.data_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8):
            kind = "eight_bit"
        elif users[table.name] == {"Conv"}:
            kind = "convolution"
        elif table.data_type == onnx.TensorProto.FLOAT and is_position_table(onnx.numpy_helper.to_array(table)):
            kind = "positions"
        else:
            kind = "other"
        out[kind] += table.ByteSize()
    return out


def pauses_lower_level_by(audio: np.ndarray) -> float:
    """How many dB quieter the speech is when the pauses are averaged in."""
    return float(10 * np.log10(speech_power(audio) / np.mean(audio**2)))


def main() -> None:
    clips = [c["clip"] for c in json.loads(CLIPS.read_text(encoding="utf-8")) if c["split"] != "pilot"]
    mixing = json.loads((ROOT / "results" / "mixing.json").read_text(encoding="utf-8"))
    quiet = {c: read(AUDIO / "quiet" / f"{c}.wav") for c in clips}
    spans = {c: voice_span(audio) for c, audio in quiet.items()}
    levels = {cond: {c: round(voice_above_background(read(AUDIO / cond / f"{c}.wav")), 2) for c in clips}
              for cond in CONDITIONS}
    band = {cond: float(np.median([r["voice_band_snr_db"] for r in mixing
                                   if r["condition"] == cond and r["clip"].startswith("test")]))
            for cond in CONDITIONS if cond != "quiet"}
    sentences = read_table(ROOT / "data" / "fleurs" / "test.tsv")
    facts = {"test_sentences": {"in_fleurs": len(sentences), "drawn_from": len(eligible(sentences))},
             "model_files": {m: file_sizes(m) for m in MODELS}, "voice_band_snr_db": band,
             "voice_start_s": {c: round(s, 2) for c, (s, _) in spans.items()},
             "voice_end_s": {c: round(e, 2) for c, (_, e) in spans.items()}, "voice_above_background_db": levels,
             "pauses_lower_level_by_db": {c: round(pauses_lower_level_by(audio), 2) for c, audio in quiet.items()},
             "encoder_tables_bytes": {f: table_bytes(ROOT / "models" / f / FILES["int8"][0]) for f in ("zipformer", "conformer")}}
    facts["model_bytes"] = {m: sum(f.values()) for m, f in facts["model_files"].items()}
    out = ROOT / "results" / "sound.json"
    out.write_text(json.dumps(facts, indent=0) + "\n", encoding="utf-8", newline="\n")
    print("written", out.name, {m: round(b / 1e6, 1) for m, b in facts["model_bytes"].items()})


if __name__ == "__main__":
    main()
