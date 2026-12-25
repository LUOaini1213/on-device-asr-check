"""Side check: does Whisper do much better with its usual beam of 5 than with greedy search?

    python scripts/whisper_beam5.py     # 200 recordings; writes results/whisper_beam5.json, can be resumed
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asrcheck.engines import load  # noqa: E402
from asrcheck.mixing import read  # noqa: E402
from asrcheck.sampling import AUDIO, CLIPS, ROOT  # noqa: E402

OUT = ROOT / "results" / "whisper_beam5.json"
clips = [c["clip"] for c in json.loads(CLIPS.read_text(encoding="utf-8")) if c["split"] == "test"]
done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
engine = load("whisper-small-int8")
for condition in ("quiet", "street_strong"):
    texts = done.setdefault(condition, {})
    for number, clip in enumerate(clips):
        if clip not in texts:
            texts[clip] = engine.transcribe(read(AUDIO / condition / f"{clip}.wav"), beam_size=5)["text"]
            if number % 10 == 9:
                OUT.write_text(json.dumps(done, ensure_ascii=False, indent=0) + "\n", encoding="utf-8", newline="\n")
OUT.write_text(json.dumps(done, ensure_ascii=False, indent=0) + "\n", encoding="utf-8", newline="\n")
print({c: len(t) for c, t in done.items()})
