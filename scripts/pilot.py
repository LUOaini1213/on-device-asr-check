"""How much noise is mild and how much is strong? Asked on 8 spare recordings (docs/design.md, section 4).

    python -m asrcheck.mixing --pilot && python scripts/pilot.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asrcheck import engines, mixing, scoring, textnorm  # noqa: E402
from asrcheck.sampling import AUDIO, CLIPS  # noqa: E402

clips = [c for c in json.loads(CLIPS.read_text(encoding="utf-8")) if c["split"] == "pilot"]
engine = engines.load("zipformer-int8")
for condition in ["quiet"] + [f"{n}_{db}dB" for n in mixing.NOISES for db in (10, 5, 0, -5, -10)]:
    counts = []
    for clip in clips:
        heard = engine.transcribe(mixing.read(AUDIO / condition / f"{clip['clip']}.wav"))["text"]
        counts.append(scoring.count(textnorm.normalise(clip["reference"]), textnorm.normalise(heard)))
    rate = scoring.cer([c["errors"] for c in counts], [c["units"] for c in counts])
    print(f"{condition:14s} {rate:6.1%} of {sum(c['units'] for c in counts)} characters wrong", flush=True)
