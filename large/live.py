"""Let an exported file listen to a set as it would run live: sherpa-onnx, small packets of sound, one thread.

    python -m large.live main-1-int8                          # the folder ASR_WORK/models/own/v3/main-1-int8, set "tuning" of the first session
    python -m large.live main-1-int8 --set choosing
    python -m large.live published --set confirming --part 0 2   # the first of two halves, to use two processors
    python -m large.live published --set choosing --blank 1      # "nothing said" gets 1 less in every step; the texts are called published-blank1

Texts go where large.hear puts them, so large.score and large.judge read both. Finished recordings are skipped.
"""
import argparse
import json

from asrcheck.mixing import read
from large import sets
from large.english import AUDIO, LISTS
from large.score import TEXTS
from tune import listen
from tune.paths import MODELS, read_json

OWN = MODELS / "own" / "v3"
SMALL = {"small-published": MODELS / "own" / "published-640.int8-repaired.onnx", "small-trained": MODELS / "own" / "noisy-640.int8-repaired.onnx",
         "small-main-25": MODELS / "own" / "small-main-25-640.int8-repaired.onnx"}  # the last one: section 49, 25% of the weights of the main run


def engine_of(name: str, blank: float = 0.0):
    """The published large file, one of ours, or a small CTC file, of the second version or of the laptop runs. blank: see large/blank.py."""
    if name in SMALL:
        path = SMALL[name]
        if blank:
            import onnx

            from large.blank import lower

            path = OWN / f"{name}-blank{blank:g}.onnx"
            if not path.exists():
                onnx.save(lower(onnx.load(SMALL[name]), blank), path)
        return listen.load("ctc", path)
    model = listen.XASR if name == "published" else OWN / name
    engine = listen.load("transducer", model)
    if blank:
        import sherpa_onnx

        engine.recogniser = sherpa_onnx.OnlineRecognizer.from_transducer(**listen.parts(model), num_threads=listen.THREADS, decoding_method="greedy_search",
                                                                         blank_penalty=blank)
    return engine


def recordings(name: str = "tuning") -> list:
    """The same list as in large.hear, which needs PyTorch: 292 sentences in seven conditions, 100 AISHELL and 193 English ones."""
    if name != "tuning":
        return sets.recordings(name)
    rows = listen.recordings("tuning") + [r for r in listen.recordings("test") if r[0] != "aishell"]
    return rows + [("english", r["clip"], AUDIO / f"{r['clip']}.wav") for r in read_json(LISTS / "english.json")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--set", default="tuning", choices=("tuning", *sets.SETS, "closed"))
    parser.add_argument("--part", nargs=2, type=int, default=(0, 1))
    parser.add_argument("--blank", type=float, default=0.0, help="taken from the value of 'nothing said' before the largest one is chosen")
    args = parser.parse_args()
    assert listen.THREADS == 1, "texts that are compared are written with one thread"
    if args.set == "closed":
        from large.closed import SYSTEMS

        assert (args.name, args.blank) in SYSTEMS, "the closed test is opened for three systems only"
    folder = TEXTS.with_name(args.set)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (f"{args.name}-blank{args.blank:g}.jsonl" if args.blank else f"{args.name}.jsonl")
    mine, of = args.part
    out = path if of == 1 else path.with_suffix(f".{mine}")
    done = {(r["condition"], r["clip"]) for p in {path, out} if p.exists() for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}
    engine = engine_of(args.name, args.blank)
    with out.open("a", encoding="utf-8", newline="\n") as f:
        for k, (condition, clip, sound) in enumerate(recordings(args.set)):
            if k % of == mine and (condition, clip) not in done:
                f.write(json.dumps({"condition": condition, "clip": clip, "text": engine.transcribe(read(sound))["text"]}, ensure_ascii=False) + "\n")
                f.flush()
    parts = [path.with_suffix(f".{k}") for k in range(of)]
    if of > 1 and all(p.exists() for p in parts):
        rows = [line for p in parts for line in p.read_text(encoding="utf-8").splitlines()]
        if len(rows) == len(recordings(args.set)):
            path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
            for p in parts:
                p.unlink(missing_ok=True)  # the other half may be tidying up at the same moment
    print(args.name, args.set, "part", mine + 1, "of", of, "done", flush=True)


if __name__ == "__main__":
    main()
