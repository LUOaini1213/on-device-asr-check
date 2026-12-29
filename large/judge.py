"""Count errors on the choosing and the confirming set, and apply the rules of docs/design.md, sections 36 and 37.

    python -m large.judge choosing published main-1-int8 --base published --keep
    python -m large.judge confirming main-1-int8 --base published --keep
    python -m large.judge gate main-1-int8
    python -m large.judge pick trial-first trial-hard trial-near      # during the session, against "start": the rule of section 36

Several recordings of one sentence are one unit for the interval: whole sentences are drawn, 5,000 rounds, the same draws for all systems.
"""
import argparse
import json

import numpy as np

from asrcheck.sampling import ROOT
from asrcheck.scoring import count
from asrcheck.textnorm import normalise
from large import english, sets
from tune.paths import WORK, read_json, write_json

RESULTS = ROOT / "results" / "v3"
ROUNDS, SEED = 5000, 20270611
GATE = 0.12  # share of fewer errors in strong noise on the confirming set; fixed in section 37
QUIET_LIMIT, MILD_LIMIT, ENGLISH_SHARE = 0.003, 0.003, 0.9
ENGLISH_LOSS = 2  # words that may be lost in the 50 recordings of the development part; the start gets about 16 right, so one word is 6% there
SAME = 0.001  # within 0.1 points the one that is named first wins


def texts_of(name: str, system: str) -> dict:
    places = (WORK / "work" / "v3" / "texts" / name / f"{system}.jsonl", RESULTS / "texts" / name / f"{system}.jsonl")
    path = next((p for p in places if p.exists()), None)
    assert path, f"no texts of {system} for {name}"
    return {(r["condition"], r["clip"]): r["text"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


class Counts:
    """Wrong characters by condition and sentence. rows: the list of the set."""

    def __init__(self, name: str, rows: list[dict] | None = None):
        self.name, self.rows = name, rows or read_json(sets.LISTS / f"{name}.json")
        self.said = {c["clip"]: normalise(c["reference"]) for c in self.rows}
        self.sentences = sorted({c["sentence"] for c in self.rows}, key=int)
        place = {s: i for i, s in enumerate(self.sentences)}
        self.where = np.array([place[c["sentence"]] for c in self.rows])
        self.units = self.together([len(self.said[c["clip"]]) for c in self.rows])
        self.draws = np.random.default_rng(SEED).integers(0, len(self.sentences), (ROUNDS, len(self.sentences)))
        self.groups = {c: (c,) for c in sets.CONDITIONS[name]} | {"strong": sets.strong(name), "mild": sets.mild(name), "all": sets.CONDITIONS[name]}

    def together(self, values) -> np.ndarray:
        """The recordings of one sentence added up."""
        return np.bincount(self.where, weights=np.asarray(values, dtype=float), minlength=len(self.sentences))

    def errors(self, system: str) -> dict[str, np.ndarray]:
        texts = texts_of(self.name, system)
        out = {c: self.together([count(self.said[r["clip"]], normalise(texts[c, r["clip"]]))["errors"] for r in self.rows]) for c in sets.CONDITIONS[self.name]}
        return {g: np.mean([out[c] for c in names], axis=0) for g, names in self.groups.items()}

    def compare(self, mine: dict, base: dict) -> dict:
        out, total = {}, self.units[self.draws].sum(1)
        for g in self.groups:
            a, b = mine[g], base[g]
            drawn_a, drawn_b = a[self.draws].sum(1), b[self.draws].sum(1)
            gap, share = (drawn_a - drawn_b) / total, 1 - drawn_a / drawn_b
            out[g] = {"rate": a.sum() / self.units.sum(), "base": b.sum() / self.units.sum(), "points": (a - b).sum() / self.units.sum(),
                      "low": np.percentile(gap, 2.5), "high": np.percentile(gap, 97.5), "fewer": 1 - a.sum() / b.sum(),
                      "fewer_low": np.percentile(share, 2.5), "fewer_high": np.percentile(share, 97.5)}
        return {g: {k: float(v) for k, v in r.items()} for g, r in out.items()}


def right_words(name: str, system: str) -> int:
    """English words right in the recordings with English words of the same part of FLEURS."""
    texts, part = texts_of(name, system), sets.SETS[name]
    clips = {r["clip"] for r in read_json(sets.LISTS / "english.json") if r["part"] == part}
    return english.right_words({k: t for (c, k), t in texts.items() if c == "english"}, clips)["right"]


def limits(result: dict, words: int, base_words: int) -> dict:
    """No noise, mild noise and English: may the system be taken at all?"""
    return {"no noise": result["quiet"]["points"] <= QUIET_LIMIT, "mild noise": result["mild"]["points"] <= MILD_LIMIT, "English": words >= ENGLISH_SHARE * base_words}


def pick(results: dict[str, dict], words: dict[str, int], base_words: int) -> str | None:
    """The fewest errors in strong noise among the systems that keep all limits. They are given from the simplest to the most involved."""
    kept = [n for n, r in results.items() if r["quiet"]["points"] <= QUIET_LIMIT and r["mild"]["points"] <= MILD_LIMIT and words[n] >= base_words - ENGLISH_LOSS]
    if not kept:
        return None
    best = min(results[n]["strong"]["rate"] for n in kept)
    return next(n for n in kept if results[n]["strong"]["rate"] <= best + SAME)


def gate(result: dict, allowed: dict) -> bool:
    """May the closed test be opened? The share on the confirming set must reach the figure, the interval must exclude zero, and no limit may be broken."""
    assert GATE is not None, "the figure is fixed before the session"
    return result["strong"]["fewer"] >= GATE and result["strong"]["high"] < 0 and all(allowed.values())


def show(system: str, base: str, result: dict) -> None:
    print(f"{system} against {base}")
    for g, r in result.items():
        print(f"  {g:14s} {100 * r['base']:6.2f} -> {100 * r['rate']:6.2f}  {100 * r['points']:+.2f} ({100 * r['low']:+.2f} to {100 * r['high']:+.2f})  "
              f"{100 * r['fewer']:+.1f}% fewer ({100 * r['fewer_low']:+.1f} to {100 * r['fewer_high']:+.1f})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("set", choices=(*sets.SETS, "gate", "pick"))
    parser.add_argument("systems", nargs="+")
    parser.add_argument("--base", help="start when picking, otherwise published")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    name = {"gate": "confirming", "pick": "choosing"}.get(args.set, args.set)
    counts = Counts(name)
    if args.set == "pick":
        start = args.base or "start"
        base, base_words = counts.errors(start), right_words(name, start)
        results = {s: counts.compare(counts.errors(s), base) for s in args.systems}
        words = {s: right_words(name, s) for s in args.systems}
        for s, r in results.items():
            print(f"{s:16s} strong {100 * r['strong']['rate']:.2f} ({100 * r['strong']['points']:+.2f}), no noise {100 * r['quiet']['points']:+.2f}, "
                  f"mild {100 * r['mild']['points']:+.2f}, English {words[s]} of {base_words}")
        print("PICKED", pick(results, words, base_words))
        return
    args.base = args.base or "published"
    base, base_words = counts.errors(args.base), right_words(name, args.base)
    for system in args.systems:
        result = counts.compare(counts.errors(system), base)
        words = right_words(name, system)
        allowed = limits(result, words, base_words)
        show(system, args.base, result)
        print(f"  English words right: {words} of the {base_words} of {args.base}; limits kept:", allowed, flush=True)
        if name == "confirming":
            for before in sorted({r["before"] for r in counts.rows}):
                part = Counts(name, [r for r in counts.rows if r["before"] == before])
                r = part.compare(part.errors(system), part.errors(args.base))["strong"]
                print(f"  strong noise, {len(part.rows)} sentences ({before}): {100 * r['base']:.2f} -> {100 * r['rate']:.2f}, {100 * r['fewer']:+.1f}% fewer "
                      f"({100 * r['fewer_low']:+.1f} to {100 * r['fewer_high']:+.1f})")
        if args.set == "gate":
            print("  the closed test may be opened:", gate(result, allowed))
        if args.keep:
            write_json(RESULTS / name / (f"{system}.json" if args.base == "published" else f"{system}-against-{args.base}.json"), {"base": args.base, "result": result, "english_right": words, "english_right_base": base_words, "limits": allowed})
            folder = RESULTS / "texts" / name
            folder.mkdir(parents=True, exist_ok=True)
            for s in (system, args.base):
                (folder / f"{s}.jsonl").write_text("".join(json.dumps({"condition": c, "clip": k, "text": t}, ensure_ascii=False) + "\n"
                                                   for (c, k), t in texts_of(name, s).items()), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
