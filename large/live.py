"""Let an exported file listen to the tuning set as it would run live: sherpa-onnx, small packets of sound, one thread.

    python -m large.live main-1-int8              # the folder ASR_WORK/models/own/v3/main-1-int8
    python -m large.live main-1-int8 --part 0 2   # the first of two halves, to use two processors

Texts go where large.hear puts them, so large.score reads both. Finished recordings are skipped.
"""
import argparse
import json

from asrcheck.mixing import read
from large.english import AUDIO, LISTS
from large.score import TEXTS
from tune import listen
from tune.paths import MODELS, read_json

OWN = MODELS / "own" / "v3"


def recordings() -> list:
    """The same list as in large.hear, which needs PyTorch: 292 sentences in seven conditions, 100 AISHELL and 193 English ones."""
    rows = listen.recordings("tuning") + [r for r in listen.recordings("test") if r[0] != "aishell"]
    return rows + [("english", r["clip"], AUDIO / f"{r['clip']}.wav") for r in read_json(LISTS / "english.json")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--part", nargs=2, type=int, default=(0, 1))
    args = parser.parse_args()
    assert listen.THREADS == 1, "texts that are compared are written with one thread"
    TEXTS.mkdir(parents=True, exist_ok=True)
    path = TEXTS / f"{args.name}.jsonl"
    mine, of = args.part
    out = path if of == 1 else path.with_suffix(f".{mine}")
    done = {(r["condition"], r["clip"]) for p in {path, out} if p.exists() for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}
    engine = listen.load("transducer", OWN / args.name)
    with out.open("a", encoding="utf-8", newline="\n") as f:
        for k, (condition, clip, sound) in enumerate(recordings()):
            if k % of == mine and (condition, clip) not in done:
                f.write(json.dumps({"condition": condition, "clip": clip, "text": engine.transcribe(read(sound))["text"]}, ensure_ascii=False) + "\n")
                f.flush()
    parts = [path.with_suffix(f".{k}") for k in range(of)]
    if of > 1 and all(p.exists() for p in parts):
        rows = [line for p in parts for line in p.read_text(encoding="utf-8").splitlines()]
        if len(rows) == len(recordings()):
            path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
            for p in parts:
                p.unlink()
    print(args.name, "part", mine + 1, "of", of, "done", flush=True)


if __name__ == "__main__":
    main()
