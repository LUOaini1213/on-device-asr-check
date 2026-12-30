"""Time the large model before and after the training, and write down its memory and how busy the machine was.

    python -m large.speed                       # the three systems of the closed test, about five minutes; best on a quiet machine
    python -m large.speed main-1-int8-blank1    # one of them

The same as tune.speed: 20 quiet test recordings of version 2, two threads, three passes, packets of 20 ms. Every system runs in a process of its own.
The stored runs are the first ones in which other programs used at most 10% of the processor in every pass.
engine_of loads the file twice when "nothing said" is lowered, and both copies are held for a moment. So the memory of these systems is also taken with one load.
"""
import subprocess
import sys
import time

import numpy as np
import psutil

from asrcheck.loudness import voice_span
from asrcheck.mixing import RATE, read
from asrcheck.speed import BUSY, PASSES, heard_times, visible_times
from large.closed import SYSTEMS
from large.judge import RESULTS
from large.live import OWN, engine_of
from tune import listen
from tune.noises import AUDIO
from tune.paths import LISTS, read_json, write_json
from tune.speed import CLIPS

NAMES = {f"{name}-blank{blank:g}" if blank else name: (name, blank) for name, blank in SYSTEMS}


def loaded_once(name: str, blank: float):
    """The same engine as engine_of gives, with the setting passed at the first load."""
    import sherpa_onnx

    engine = object.__new__(listen.Streaming)
    engine.recogniser = sherpa_onnx.OnlineRecognizer.from_transducer(**listen.parts(listen.XASR if name == "published" else OWN / name), num_threads=listen.THREADS,
                                                                     decoding_method="greedy_search", blank_penalty=blank)
    return engine


def measure(system: str, load=engine_of) -> dict:
    listen.THREADS = 2
    sounds = [read(AUDIO / "test" / "quiet" / f"{c['clip']}.wav") for c in read_json(LISTS / "test.json")[:CLIPS]]
    seconds = sum(map(len, sounds)) / RATE
    me = psutil.Process()
    before = me.memory_info().rss
    engine = load(*NAMES[system])
    loaded = me.memory_info().rss
    engine.transcribe(sounds[0], packet=320)  # warm up, not timed
    rows = []
    for _ in range(PASSES):
        psutil.cpu_percent()
        own, wall = sum(me.cpu_times()[:2]), time.perf_counter()
        outputs = [engine.transcribe(s, packet=320) for s in sounds]
        wall, own = time.perf_counter() - wall, sum(me.cpu_times()[:2]) - own
        rows.append({"time_per_audio_second": round(sum(o["compute_s"] for o in outputs) / seconds, 4),
                     "load_by_others_pct": round(max(0.0, psutil.cpu_percent() - 100 * own / wall / psutil.cpu_count()), 1)})
    memory = me.memory_info()
    peak = getattr(memory, "peak_wset", memory.rss)
    starts = [voice_span(s)[0] for s in sounds]
    steps = [[(heard, took, len(text)) for heard, took, text in o["steps"]] for o in outputs]
    first, waiting = (round(float(np.median([times(s)[0] - b for s, b in zip(steps, starts)])), 2) for times in (visible_times, heard_times))
    return {"system": system, "clips": CLIPS, "audio_s": round(seconds, 1), "passes": rows, "provisional": max(r["load_by_others_pct"] for r in rows) > BUSY,
            "first_character_s": first, "first_character_waiting_s": waiting,
            "memory_added_mb": {k: round((v - before) / 1e6) for k, v in (("after_load", loaded), ("after_use", memory.rss), ("peak", peak))}}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        found = measure(sys.argv[2])
        write_json(RESULTS / "speed" / f"{sys.argv[2]}.json", found)
        print(sys.argv[2], [p["time_per_audio_second"] for p in found["passes"]], found["first_character_s"], found["memory_added_mb"],
              "others used", [p["load_by_others_pct"] for p in found["passes"]], "%", flush=True)
    elif sys.argv[1:2] == ["--loaded-once"]:
        path = RESULTS / "speed" / f"{sys.argv[2]}.json"
        found = measure(sys.argv[2], loaded_once)
        write_json(path, read_json(path) | {"memory_loaded_once_mb": found["memory_added_mb"]})
        print(sys.argv[2], "loaded once", found["memory_added_mb"], flush=True)
    else:
        for name in sys.argv[1:] or NAMES:
            subprocess.run([sys.executable, "-m", "large.speed", "--one", name], check=True)
            if NAMES[name][1]:
                subprocess.run([sys.executable, "-m", "large.speed", "--loaded-once", name], check=True)
