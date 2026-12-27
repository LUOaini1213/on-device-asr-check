"""Error rates on the tuning set with intervals, each system beside the published file.

    python -m large.score published                # collects the published file's texts from tune.listen into results/v3/texts
    python -m large.score trial-a trial-b          # texts written by large.hear, compared with "published" and with "start"
    python -m large.score trial-a --keep           # and keep texts and table in results/v3

The draws are the same for all systems (whole sentences, 5,000 rounds), so differences are paired.
"""
import argparse
import json

import numpy as np

from asrcheck.sampling import ROOT
from asrcheck.scoring import cer, count, interval, paired_difference, resamples
from asrcheck.textnorm import normalise
from large import english
from tune import listen
from tune.noises import CONDITIONS, STRONG
from tune.paths import WORK, read_json, write_json

RESULTS = ROOT / "results" / "v3"
TEXTS = WORK / "work" / "v3" / "texts" / "tuning"
ROUNDS, SEED = 5000, 20270603
PARTS = ("tuning", "test")  # the 93 tuning and the 199 test sentences of the second version


def published() -> None:
    rows = listen.rows_of("xasr-480-int8", "tuning")
    rows += [r for r in listen.rows_of("xasr-480-int8", "test") if r["condition"] != "aishell"]
    out = RESULTS / "texts" / "published.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({k: r[k] for k in ("condition", "clip", "text")}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(len(rows), "texts of the published file")


def references() -> dict[str, list[str]]:
    """The 292 sentences, in a fixed order, without the AISHELL ones."""
    out = {}
    for part in PARTS:
        said = listen.references(part)
        out.update({c["clip"]: said[c["clip"]] for c in read_json(listen.LISTS / f"{part}.json")})
    return out


def texts_of(name: str) -> dict:
    path = next(p for p in (TEXTS / f"{name}.jsonl", RESULTS / "texts" / f"{name}.jsonl") if p.exists())
    return {(r["condition"], r["clip"]): r["text"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def errors_of(texts: dict, said: dict) -> dict[str, np.ndarray]:
    """Wrong characters of every sentence, for each condition. A missing recording is an error, not a zero."""
    return {c: np.array([count(said[k], normalise(texts[c, k]))["errors"] for k in said]) for c in CONDITIONS}


def table(name: str, errors: dict, base: dict, units: np.ndarray, draws: np.ndarray) -> dict:
    """Rate, difference to the base with its interval, and by what share there are fewer errors."""
    out = {}
    for what in (*CONDITIONS, "strong", "seven"):
        names = {"strong": STRONG, "seven": CONDITIONS}.get(what, (what,))
        a, b = (np.mean([e[c] for c in names], axis=0) for e in (errors, base))
        gap, low, high = paired_difference(a, b, units, draws)
        share = 1 - a[draws].sum(axis=1) / b[draws].sum(axis=1)
        out[what] = {"cer": cer(a, units), "interval": interval(a, units, draws), "gap": gap, "gap_low": low, "gap_high": high,
                     "fewer": float(1 - a.sum() / b.sum()), "fewer_low": float(np.percentile(share, 2.5)), "fewer_high": float(np.percentile(share, 97.5))}
    return out


def show(name: str, base: str, t: dict) -> None:
    print(f"{name} against {base}")
    for what, r in t.items():
        print(f"  {what:14s} {100 * r['cer']:6.2f}   {100 * r['gap']:+6.2f} ({100 * r['gap_low']:+.2f} to {100 * r['gap_high']:+.2f})   "
              f"{100 * r['fewer']:+6.1f}% fewer ({100 * r['fewer_low']:+.1f} to {100 * r['fewer_high']:+.1f})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--base", nargs="*", default=["published", "start"])
    args = parser.parse_args()
    if args.names == ["published"]:
        published()
        return
    said = references()
    units = np.array([len(v) for v in said.values()])
    draws = resamples(len(units), ROUNDS, SEED)
    bases = {b: errors_of(texts_of(b), said) for b in args.base}
    for name in args.names:
        texts = texts_of(name)
        errors = errors_of(texts, said)
        result = {b: table(name, errors, e, units, draws) for b, e in bases.items() if b != name}
        for b, t in result.items():
            show(name, b, t)
        words = english.right_words({k: t for (c, k), t in texts.items() if c == "english"}) if any(c == "english" for c, _ in texts) else None
        print("  English words", words, flush=True)
        if args.keep:
            write_json(RESULTS / "tuning" / f"{name}.json", {"against": result, "english": words})
            (RESULTS / "texts").mkdir(parents=True, exist_ok=True)
            (RESULTS / "texts" / f"{name}.jsonl").write_text("".join(json.dumps({"condition": c, "clip": k, "text": t}, ensure_ascii=False) + "\n"
                                                             for (c, k), t in texts.items()), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
