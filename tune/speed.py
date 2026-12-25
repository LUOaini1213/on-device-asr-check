"""Time the models of the second version three times and write down how busy the machine was.

    python -m tune.speed                  # all, about five minutes; best on a quiet machine
    python -m tune.speed trained-int8     # one of them

20 quiet test recordings, two threads. For the streaming models the wait for the first character is measured too, on
the clock of the speaker: sound is handed over in 20 ms packets at the speed of speech.
"""
import subprocess
import sys
import time

import numpy as np
import psutil

from asrcheck.loudness import voice_span
from asrcheck.mixing import RATE, read
from asrcheck.speed import BUSY, PASSES, heard_times, visible_times
from tune.denoise import make
from tune import listen
from tune.listen import SYSTEMS, load
from tune.noises import AUDIO
from tune.paths import LISTS, RESULTS, read_json, write_json

CLIPS = 20
NAMES = [n for n in SYSTEMS if n not in ("publisher-int8", "control-int8")]


def measure(name: str) -> dict:
    listen.THREADS = 2
    clips = [c["clip"] for c in read_json(LISTS / "test.json")][:CLIPS]
    sounds = [read(AUDIO / "test" / "quiet" / f"{c}.wav") for c in clips]
    seconds = sum(map(len, sounds)) / RATE
    me = psutil.Process()
    before = me.memory_info().rss
    engine = make(name.removeprefix("filter-")) if name.startswith("filter-") else load(*SYSTEMS[name])

    def once(sound):
        if not name.startswith("filter-"):
            return engine.transcribe(sound, packet=320)
        began = time.perf_counter()
        engine.run(sound.astype(np.float32), RATE)
        return dict(compute_s=time.perf_counter() - began, steps=[])

    once(sounds[0])  # warm up, not timed
    rows = []
    for _ in range(PASSES):
        psutil.cpu_percent()
        own, wall = sum(me.cpu_times()[:2]), time.perf_counter()
        outputs = [once(s) for s in sounds]
        wall, own = time.perf_counter() - wall, sum(me.cpu_times()[:2]) - own
        rows.append({"time_per_audio_second": round(sum(o["compute_s"] for o in outputs) / seconds, 4),
                     "load_by_others_pct": round(max(0.0, psutil.cpu_percent() - 100 * own / wall / psutil.cpu_count()), 1)})
    result = {"system": name, "clips": CLIPS, "audio_s": round(seconds, 1), "passes": rows,
              "memory_added_mb": round((getattr(me.memory_info(), "peak_wset", me.memory_info().rss) - before) / 1e6),
              "provisional": max(r["load_by_others_pct"] for r in rows) > BUSY}
    if outputs[0]["steps"]:
        starts = [voice_span(s)[0] for s in sounds]
        steps = [[(heard, took, len(text)) for heard, took, text in o["steps"]] for o in outputs]
        for key, times in (("first_character_s", visible_times), ("first_character_waiting_s", heard_times)):
            result[key] = round(float(np.median([times(s)[0] - b for s, b in zip(steps, starts)])), 2)
    return result


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        found = measure(sys.argv[2])
        write_json(RESULTS / "speed" / f"{sys.argv[2]}.json", found)
        print(sys.argv[2], [p["time_per_audio_second"] for p in found["passes"]], found.get("first_character_s"),
              "others used", [p["load_by_others_pct"] for p in found["passes"]], "%", flush=True)
    else:
        for name in sys.argv[1:] or [*NAMES, "filter-gtcrn", "filter-dpdfnet2"]:
            subprocess.run([sys.executable, "-m", "tune.speed", "--one", name], check=True)
