"""Let the models of the second version listen, and keep what they write, one line per recording.

    python -m tune.listen tuning published-int8 trained-int8       # choices are made on these
    python -m tune.listen test all                                 # the one scoring run
    python -m tune.listen tuning --file trial=C:/some/model.onnx   # a CTC file that is not in the list yet

Finished recordings are skipped, so an interrupted run goes on where it stopped.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from asrcheck.mixing import read
from asrcheck.sampling import ROOT
from asrcheck.scoring import count
from asrcheck.textnorm import normalise
from tune.noises import AUDIO, CONDITIONS, STRONG
from tune.paths import DATA, LISTS, MODELS, RESULTS, RUNS, read_json

RATE = 16000
# With two threads the 8-bit files write other texts for a tenth to half of the recordings; the error rates move by at most 0.2 points.
# The stored texts come back exactly with one. tune.speed always uses two.
THREADS = int(os.environ.get("LISTEN_THREADS", 1))
TAIL = RATE  # one second of silence after the end, so that every streaming model can finish its last step
OWN = MODELS / "own"
XASR = MODELS / "xasr" / "sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-int8-2026-06-05"
PUBLISHER = MODELS / "small2026" / "ctc-chunk-32-left-128.int8.onnx"
TOKENS = MODELS / "small2026" / "tokens.txt"

RUNS_SCORED = {"noisy": "noisy-8-int8", "noisy-long": "noisy-16-int8"}  # training run: name of its 8-bit file


def chosen_run() -> str:
    """The noisy run with fewer errors on the tuning set, written down by tune.choose."""
    path = RESULTS / "choices.json"
    return read_json(path).get("run", {}).get("chosen", "noisy") if path.exists() else "noisy"


TRAINED = chosen_run()
# name: (kind, file or folder). "trained" is the chosen run, so trained-int8 is the same file as one of the two runs.
SYSTEMS = {
    "publisher-int8": ("ctc", PUBLISHER),
    "published-int8": ("ctc", OWN / "published-640.int8-repaired.onnx"),
    "control-int8": ("ctc", OWN / "clean-640.int8-repaired.onnx"),
    "noisy-8-int8": ("ctc", OWN / "noisy-640.int8-repaired.onnx"),
    "noisy-16-int8": ("ctc", OWN / "noisy-long-640.int8-repaired.onnx"),
    "trained-int8": ("ctc", OWN / f"{TRAINED}-640.int8-repaired.onnx"),
    "trained-fp32": ("ctc", OWN / f"{TRAINED}-640.onnx"),
    "trained-4bit": ("ctc", OWN / f"{TRAINED}-640.4bit.onnx"),
    "published-int8-320": ("ctc", OWN / "published-320.int8-repaired.onnx"),
    "trained-int8-320": ("ctc", OWN / f"{TRAINED}-320.int8-repaired.onnx"),
    "zipformer-int8": ("transducer", ROOT / "models" / "zipformer"),
    "conformer-int8": ("conformer", ROOT / "models" / "conformer"),
    "xasr-480-int8": ("transducer", XASR),
}


def parts(folder: Path) -> dict[str, str]:
    """Encoder and joiner in 8 bits, decoder as published for that model."""
    def one(name):
        found = sorted(folder.glob(f"{name}*.onnx"), key=lambda p: (p.name.endswith(".int8.onnx") == (name == "decoder"), p.name))
        return str(found[0])
    return dict(encoder=one("encoder"), decoder=one("decoder"), joiner=one("joiner"), tokens=str(folder / "tokens.txt"))


def files(name: str) -> list[Path]:
    kind, path = SYSTEMS[name]
    return [path] if kind == "ctc" else [Path(p) for k, p in parts(path).items() if k != "tokens"]


class Streaming:
    streaming = True

    def __init__(self, kind: str, path: Path, tokens: Path):
        import sherpa_onnx

        if kind == "ctc":
            self.recogniser = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
                tokens=str(tokens), model=str(path), num_threads=THREADS, decoding_method="greedy_search")
        else:
            self.recogniser = sherpa_onnx.OnlineRecognizer.from_transducer(
                **parts(path), num_threads=THREADS, decoding_method="greedy_search")

    def transcribe(self, audio: np.ndarray, packet: int = 1600) -> dict:
        recogniser, stream = self.recogniser, self.recogniser.create_stream()
        audio = np.concatenate([audio, np.zeros(TAIL)]).astype(np.float32)
        steps, spent = [], 0.0
        for start in range(0, len(audio), packet):
            began = time.perf_counter()
            stream.accept_waveform(RATE, audio[start:start + packet])
            decoded = False
            while recogniser.is_ready(stream):
                recogniser.decode_stream(stream)
                decoded = True
            took = time.perf_counter() - began
            spent += took
            if decoded:
                steps.append((round(min(start + packet, len(audio)) / RATE, 3), round(took, 4), recogniser.get_result(stream)))
        return dict(text=recogniser.get_result(stream), compute_s=spent, steps=steps)


class Whole:
    streaming = False

    def __init__(self, kind: str, path: Path, tokens: Path):
        import sherpa_onnx

        self.recogniser = sherpa_onnx.OfflineRecognizer.from_transducer(**parts(path), num_threads=THREADS,
                                                                         decoding_method="greedy_search")

    def transcribe(self, audio: np.ndarray, packet: int = 0) -> dict:
        began = time.perf_counter()
        stream = self.recogniser.create_stream()
        stream.accept_waveform(RATE, audio.astype(np.float32))
        self.recogniser.decode_stream(stream)
        return dict(text=stream.result.text, compute_s=time.perf_counter() - began, steps=[])


def load(kind: str, path: Path, tokens: Path = TOKENS):
    return (Whole if kind == "conformer" else Streaming)(kind, path, tokens)


def recordings(split: str) -> list[tuple[str, str, Path]]:
    """(condition, clip, sound file) of a set. The AISHELL sentences are one more condition."""
    clips = [c["clip"] for c in read_json(LISTS / f"{split}.json")]
    out = [(c, k, AUDIO / split / c / f"{k}.wav") for c in CONDITIONS for k in clips]
    if split == "test":
        out += [("aishell", c["clip"], DATA / "aishell" / "test" / f"{c['clip']}.wav") for c in read_json(LISTS / "aishell_test.json")]
    else:
        out += [("aishell", c["clip"], AUDIO / split / "aishell" / f"{c['clip']}.wav") for c in read_json(LISTS / "tuning_aishell.json")]
    return out


def references(split: str) -> dict[str, list[str]]:
    more = "aishell_test" if split == "test" else "tuning_aishell"
    rows = read_json(LISTS / f"{split}.json") + read_json(LISTS / f"{more}.json")
    return {c["clip"]: normalise(c.get("reference") or c["text"]) for c in rows}


def folder(split: str) -> Path:
    return RESULTS / "outputs" if split == "test" else RUNS / "tuning"


def rows_of(name: str, split: str) -> list[dict]:
    if split == "test" and name == "trained-int8":  # the same file as one of the two noisy runs, stored under that name
        name = RUNS_SCORED[TRAINED]
    path = folder(split) / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def run(name: str, split: str, engine, only=None, sound=read) -> None:
    done = {(r["condition"], r["clip"]) for r in rows_of(name, split)}
    folder(split).mkdir(parents=True, exist_ok=True)
    with (folder(split) / f"{name}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        for condition, clip, path in recordings(split):
            if (condition, clip) in done or (only and condition not in only):
                continue
            out = engine.transcribe(sound(path))
            f.write(json.dumps({"condition": condition, "clip": clip, "text": out["text"],
                                "compute_s": round(out["compute_s"], 3)}, ensure_ascii=False) + "\n")
            f.flush()


def rates(name: str, split: str) -> dict[str, float]:
    """Error rate for every condition, plus the mean of the strong noises and of all seven conditions."""
    said, totals = references(split), {}
    for r in rows_of(name, split):
        c = count(said[r["clip"]], normalise(r["text"]))
        wrong, units = totals.get(r["condition"], (0, 0))
        totals[r["condition"]] = (wrong + c["errors"], units + c["units"])
    out = {k: w / u for k, (w, u) in totals.items()}
    if all(c in out for c in STRONG):
        out["strong"] = float(np.mean([out[c] for c in STRONG]))
    if all(c in out for c in CONDITIONS):
        out["seven"] = float(np.mean([out[c] for c in CONDITIONS]))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("tuning", "test"))
    parser.add_argument("systems", nargs="*")
    parser.add_argument("--file", action="append", default=[], help="name=path of a CTC model outside the list")
    parser.add_argument("--only", nargs="*", help="only these conditions")
    args = parser.parse_args()
    every = [n for n, (_, path) in SYSTEMS.items() if n != "trained-int8" and path.exists()]
    chosen = {n: SYSTEMS[n] for n in (every if args.systems == ["all"] else args.systems)}
    for item in args.file:
        name, path = item.split("=", 1)
        chosen[name] = ("ctc", Path(path))
    for name, (kind, path) in chosen.items():
        began, tokens = time.time(), path.with_name("tokens.txt")  # the 2025 model has other tokens than the 2026 one
        run(name, args.split, load(kind, path, tokens if tokens.exists() else TOKENS), args.only)
        print(name, {k: round(100 * v, 1) for k, v in rates(name, args.split).items()}, f"{time.time() - began:.0f} s", flush=True)
