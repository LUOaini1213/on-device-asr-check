"""Facts taken once from the audio and the model files, so that scoring later needs neither.

    python -m asrcheck.sound     # writes results/sound.json
"""
import json

import numpy as np

from asrcheck.engines import MODELS, file_sizes
from asrcheck.loudness import voice_above_background, voice_span
from asrcheck.mixing import CONDITIONS, read
from asrcheck.sampling import AUDIO, CLIPS, ROOT


def main() -> None:
    clips = [c["clip"] for c in json.loads(CLIPS.read_text(encoding="utf-8")) if c["split"] != "pilot"]
    mixing = json.loads((ROOT / "results" / "mixing.json").read_text(encoding="utf-8"))
    spans = {c: voice_span(read(AUDIO / "quiet" / f"{c}.wav")) for c in clips}
    levels = {cond: {c: round(voice_above_background(read(AUDIO / cond / f"{c}.wav")), 2) for c in clips}
              for cond in CONDITIONS}
    band = {cond: float(np.median([r["voice_band_snr_db"] for r in mixing
                                   if r["condition"] == cond and r["clip"].startswith("test")]))
            for cond in CONDITIONS if cond != "quiet"}
    facts = {"model_files": {m: file_sizes(m) for m in MODELS}, "voice_band_snr_db": band,
             "voice_start_s": {c: round(s, 2) for c, (s, _) in spans.items()},
             "voice_end_s": {c: round(e, 2) for c, (_, e) in spans.items()}, "voice_above_background_db": levels}
    facts["model_bytes"] = {m: sum(f.values()) for m, f in facts["model_files"].items()}
    out = ROOT / "results" / "sound.json"
    out.write_text(json.dumps(facts, indent=0) + "\n", encoding="utf-8", newline="\n")
    print("written", out.name, {m: round(b / 1e6, 1) for m, b in facts["model_bytes"].items()})


if __name__ == "__main__":
    main()
