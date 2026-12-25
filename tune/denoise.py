"""A small noise filter in front of the recogniser, mixed with the original sound.

    python -m tune.denoise clean tuning gtcrn dpdfnet2      # keep the filtered sound, with the time it took
    python -m tune.denoise listen tuning trained-int8       # every filter and share; a filter's name at the end runs only that one
    python -m tune.denoise choose trained-int8              # results/v2/filter_choice.json
    python -m tune.denoise clean test && python -m tune.denoise listen test trained-int8    # once

A filter takes away noise and a bit of the voice. Mixing the original back in hides that damage from the recogniser.
"""
import json
import sys
import time

import numpy as np

from asrcheck.mixing import RATE, read, save
from tune import listen as listen_module
from tune.listen import SYSTEMS, load, rates, recordings, run
from tune.noises import CONDITIONS, STRONG
from tune.paths import MODELS, RESULTS, RUNS, read_json, write_json

FILES = {"gtcrn": MODELS / "denoise" / "gtcrn_simple.onnx", "dpdfnet2": MODELS / "denoise" / "dpdfnet2.onnx"}
SHARES = (0.25, 0.5, 0.75, 1.0)
QUIET_LIMIT = 0.005  # quiet may get at most 0.5 points worse
CHOICE = RESULTS / "filter_choice.json"


def make(kind: str):
    import sherpa_onnx as s

    model = s.OfflineSpeechDenoiserModelConfig(num_threads=listen_module.THREADS, provider="cpu")
    if kind == "gtcrn":
        model.gtcrn = s.OfflineSpeechDenoiserGtcrnModelConfig(model=str(FILES[kind]))
    else:
        model.dpdfnet = s.OfflineSpeechDenoiserDpdfNetModelConfig(model=str(FILES[kind]))
    return s.OfflineSpeechDenoiser(s.OfflineSpeechDenoiserConfig(model=model))


def place(kind: str, split: str, condition: str, clip: str):
    return RUNS / "filtered" / kind / split / condition / f"{clip}.wav"


def clean(split: str, kinds: list[str]) -> None:
    for kind in kinds:
        engine, log = make(kind), RUNS / "filtered" / f"{kind}-{split}.jsonl"
        for condition, clip, path in recordings(split):
            out = place(kind, split, condition, clip)
            if out.exists():
                continue
            sound = read(path).astype(np.float32)
            began = time.perf_counter()
            heard = engine.run(sound, RATE)
            took = time.perf_counter() - began
            assert heard.sample_rate == RATE
            result = np.zeros(len(sound))
            result[:min(len(sound), len(heard.samples))] = heard.samples[:len(sound)]
            save(out, result)
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps([condition, clip, round(took, 3), round(len(sound) / RATE, 2)]) + "\n")
        print(kind, split, "done", flush=True)


def blend(original: np.ndarray, filtered: np.ndarray, share: float) -> np.ndarray:
    return (1 - share) * original + share * filtered


def reader(kind: str, split: str, share: float):
    """Reads a recording the way the recogniser gets it behind the filter."""
    def sound(path):
        return blend(read(path), read(place(kind, split, path.parent.name if path.parent.name in CONDITIONS else "aishell", path.stem)), share)
    return sound


def name_of(system: str, kind: str, share: float) -> str:
    return f"{system}+{kind}-{round(100 * share)}"


def choose(system: str) -> dict:
    """Fewest errors in strong noise among the mixes that leave quiet alone. No filter is one of the candidates."""
    none = rates(system, "tuning")
    table = {"none": none}
    for kind in FILES:
        for share in SHARES:
            table[f"{kind}-{round(100 * share)}"] = rates(name_of(system, kind, share), "tuning")
    allowed = {k: v for k, v in table.items() if k != "none" and v["quiet"] - none["quiet"] <= QUIET_LIMIT}
    best = min(allowed or {k: v for k, v in table.items() if k != "none"}, key=lambda k: table[k]["strong"])
    return {"system": system, "strong": list(STRONG), "rates": table, "best": best, "gain_in_strong_noise": none["strong"] - table[best]["strong"]}


def listen(split: str, system: str, *kinds: str) -> None:
    engine = load(*SYSTEMS[system])
    if split == "test":
        kind, share = read_json(CHOICE)["best"].rsplit("-", 1)
        pairs = [(kind, int(share) / 100)]
    else:
        pairs = [(kind, share) for kind in kinds or FILES for share in SHARES]
        if "dpdfnet2" not in kinds:
            run(system, split, engine)  # nothing in front, to compare with
    for kind, share in pairs:
        name = name_of(system, kind, share)
        run(name, split, engine, sound=reader(kind, split, share))
        print(name, {k: round(100 * v, 1) for k, v in rates(name, split).items()}, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "clean":
        clean(sys.argv[2], sys.argv[3:] or [read_json(CHOICE)["best"].rsplit("-", 1)[0]])
    elif sys.argv[1] == "listen":
        listen(*sys.argv[2:])
    else:
        write_json(CHOICE, choose(sys.argv[2]))
        print(read_json(CHOICE)["best"], read_json(CHOICE)["gain_in_strong_noise"])
