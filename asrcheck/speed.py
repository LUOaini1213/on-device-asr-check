"""Time every model three times and write down how busy the machine was.

    python -m asrcheck.speed                 # all models, about five minutes; best on a quiet machine
    python -m asrcheck.speed zipformer-int8  # one model

Each model runs in its own process, so its peak memory is its own.
"""
import json
import subprocess
import sys
import time

import numpy as np
import psutil

from asrcheck.engines import MODELS, load
from asrcheck.mixing import read
from asrcheck.sampling import AUDIO, CLIPS, ROOT

OUT = ROOT / "results" / "speed"
CLIPS_TIMED, PASSES = 20, 3
BUSY = 15.0  # percent of the processor used by other programs; above this a timing is provisional


def visible_times(steps: list) -> tuple[float, float]:
    """Play the packets at the speed of speech and return when the first and the last text shows.

    A chunk can only start when its sound has arrived and the chunk before it is finished.
    """
    clock, shown, first, last = 0.0, 0, None, 0.0
    for heard, took, characters in steps:
        clock = max(clock, heard) + took
        if characters and first is None:
            first = clock
        if characters != shown:
            shown, last = characters, clock
    return first, last


def heard_times(steps: list) -> tuple[float, float]:
    """The same with a processor that needs no time: only the waiting for sound is left."""
    return visible_times([(heard, 0.0, characters) for heard, _, characters in steps])


def measure(model: str) -> dict:
    clips = [c for c in json.loads(CLIPS.read_text(encoding="utf-8")) if c["split"] == "test"][:CLIPS_TIMED]
    audio = [read(AUDIO / "quiet" / f"{c['clip']}.wav") for c in clips]
    seconds = sum(len(a) for a in audio) / 16000
    me, cores = psutil.Process(), psutil.cpu_count()
    before = me.memory_info().rss
    began = time.perf_counter()
    engine = load(model)
    load_s = time.perf_counter() - began
    engine.transcribe(audio[0])  # warm up, not timed
    passes = []
    for _ in range(PASSES):
        idle_load = psutil.cpu_percent(interval=1.0)
        psutil.cpu_percent()
        own, wall = sum(me.cpu_times()[:2]), time.perf_counter()
        outputs = [engine.transcribe(a) for a in audio]
        wall, own = time.perf_counter() - wall, sum(me.cpu_times()[:2]) - own
        others = max(0.0, psutil.cpu_percent() - 100 * own / wall / cores)
        spent = [o["compute_s"] for o in outputs]
        row = {"time_per_audio_second": round(sum(spent) / seconds, 4), "processor_time_per_audio_second": round(own / seconds, 4),
               "load_before_pct": idle_load,
               "load_by_others_pct": round(others, 1), "compute_s": [round(s, 3) for s in spent]}
        if engine.streaming:
            gaps = [np.subtract(visible_times(o["steps"]), heard_times(o["steps"])) for o in outputs]
            row["first_text_compute_s"] = round(float(np.median([g[0] for g in gaps])), 3)
            row["last_text_compute_s"] = round(float(np.median([g[1] for g in gaps])), 3)
        passes.append(row)
    memory = me.memory_info()
    return {"model": model, "clips": CLIPS_TIMED, "audio_s": round(seconds, 1), "load_s": round(load_s, 2),
            "memory_added_mb": round((getattr(memory, "peak_wset", memory.rss) - before) / 1e6),
            "provisional": max(p["load_by_others_pct"] for p in passes) > BUSY, "passes": passes}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        result = measure(sys.argv[2])
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{sys.argv[2]}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(sys.argv[2], [p["time_per_audio_second"] for p in result["passes"]],
              "others used", [p["load_by_others_pct"] for p in result["passes"]], "%", flush=True)
    else:
        for name in sys.argv[1:] or MODELS:
            subprocess.run([sys.executable, "-m", "asrcheck.speed", "--one", name], check=True)
