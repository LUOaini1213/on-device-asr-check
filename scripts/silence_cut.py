"""Does cutting the silence away stop the Conformer from writing extra words?

    python scripts/silence_cut.py                    # nothing left to do: the saved outputs are complete
    python scripts/silence_cut.py --out work/fresh   # listen again, some minutes

Added after scoring, to test an explanation. The sound before and after the voice is cut off, except for
0.2 seconds on each side. The voice times come from the recording without added noise (results/sound.json).
A real device would have to find them in the noise, so this shows the best case.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from asrcheck.engines import RATE, confidence, load  # noqa: E402
from asrcheck.mixing import read  # noqa: E402
from asrcheck.recognise import RAW, rows_of  # noqa: E402
from asrcheck.sampling import AUDIO, CLIPS  # noqa: E402
from asrcheck.summary import CUT, CUT_CONDITIONS  # noqa: E402

MARGIN = 0.2


def main(folder: Path) -> None:
    sound = json.loads((ROOT / "results" / "sound.json").read_text(encoding="utf-8"))
    clips = [c["clip"] for c in json.loads(CLIPS.read_text(encoding="utf-8")) if c["split"] == "test"]
    done = {(r["condition"], r["clip"]) for r in rows_of(CUT, folder)}
    todo = [(cond, clip) for cond in CUT_CONDITIONS for clip in clips if (cond, clip) not in done]
    engine = load("conformer-int8") if todo else None
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{CUT}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        for condition, clip in todo:
            audio = read(AUDIO / condition / f"{clip}.wav")
            start = max(0, round((sound["voice_start_s"][clip] - MARGIN) * RATE))
            end = round((sound["voice_end_s"][clip] + MARGIN) * RATE)
            out = engine.transcribe(audio[start:end])
            f.write(json.dumps({"condition": condition, "clip": clip, "text": out["text"],
                                "confidence": round(confidence(out), 4)}, ensure_ascii=False) + "\n")
            f.flush()
    print(f"{CUT}: {len(todo)} recordings run now, {len(done)} were there already")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RAW, help="folder for the outputs")
    main(parser.parse_args().out)
