"""Run the models over the recordings and keep every output, one line per recording.

    python -m asrcheck.recognise zipformer-int8 whisper-small-int8     # all if no name is given
    python -m asrcheck.recognise --minutes 9 conformer-fp32            # stop cleanly, go on later

Finished recordings are skipped, so an interrupted run continues where it stopped.
"""
import argparse
import json
import time

import psutil

from asrcheck.engines import ALL, PLANNED_WHISPER, confidence, load
from asrcheck.mixing import CONDITIONS, read
from asrcheck.sampling import AUDIO, CLIPS, ROOT
from asrcheck.speed import heard_times

RAW = ROOT / "results" / "outputs"
SPLITS = ("test", "threshold")


def rows_of(model: str) -> list[dict]:
    path = RAW / f"{model}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def run(model: str, deadline: float) -> bool:
    # The planned Whisper run is kept for its error rate only, so it needs no threshold recordings.
    splits = ("test",) if model == PLANNED_WHISPER else SPLITS
    clips = [c for c in json.loads(CLIPS.read_text(encoding="utf-8")) if c["split"] in splits]
    done = {(r["condition"], r["clip"]) for r in rows_of(model)}
    todo = [(cond, c["clip"]) for cond in CONDITIONS for c in clips if (cond, c["clip"]) not in done]
    if not todo:
        return True
    engine = load(model)
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / f"{model}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        for condition, clip in todo:
            if time.time() > deadline:
                return False
            out = engine.transcribe(read(AUDIO / condition / f"{clip}.wav"))
            row = {"condition": condition, "clip": clip, "text": out["text"],
                   "confidence": round(confidence(out), 4), "compute_s": round(out["compute_s"], 3)}
            if engine.streaming:
                # Seconds of sound that had to arrive before the first and the last character showed.
                row["first_heard_s"], row["last_heard_s"] = heard_times(out["steps"])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print(f"{model}: complete; peak memory {psutil.Process().memory_info().peak_wset / 1e6:.0f} MB"
          if hasattr(psutil.Process().memory_info(), "peak_wset") else f"{model}: complete", flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=list(ALL))
    parser.add_argument("--minutes", type=float, default=600)
    args = parser.parse_args()
    end = time.time() + args.minutes * 60
    for name in args.models or list(ALL):
        print(name, "complete" if run(name, end) else "stopped at the time limit, run again to go on", flush=True)
