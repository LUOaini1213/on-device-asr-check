"""How likely is it that a model which reaches a certain gain on the confirming set also reaches 10% on the closed test?

    python -m large.chance main-1-int8        # uses the stored texts of the published file and of this model on both open sets

Three things lie between the two figures: which sentences happen to be in a set, which noise recordings, and the kind of sentences. The first two are
taken from the open sets: whole sentences are drawn anew, and the gain is looked at recording by recording. The third is not known; half a
percentage point less is assumed for it. The result fixes the figure of the gate (docs/design.md, section 37).
"""
import json
import math
import sys

import numpy as np

from asrcheck.scoring import count
from asrcheck.textnorm import normalise
from large import sets
from large.judge import Counts, texts_of
from tune.paths import read_json

GOAL, CLOSED_SENTENCES, OTHER_SENTENCES = 0.10, 250, 0.005
ROUNDS = 4000


def by_recording(system: str, base: str = "published") -> list[dict]:
    """The gain in strong noise for every noise recording of the open sets, and its spread from drawing sentences."""
    out, rng = [], np.random.default_rng(5)
    for name in sets.SETS:
        rows = {c["clip"]: c for c in read_json(sets.LISTS / f"{name}.json")}
        said = {k: normalise(c["reference"]) for k, c in rows.items()}
        mine, theirs, groups = texts_of(name, system), texts_of(name, base), {}
        for r in read_json(sets.LISTS / f"mixing_{name}.json"):
            if r["condition"].endswith("_strong"):
                groups.setdefault((r["condition"].split("_")[0], r["noise"]), []).append((r["condition"], r["clip"]))
        for (kind, noise), keys in groups.items():
            a, b = (np.array([count(said[k], normalise(t[c, k]))["errors"] for c, k in keys], dtype=float) for t in (mine, theirs))
            draws = rng.integers(0, len(keys), (ROUNDS, len(keys)))
            out.append({"set": name, "kind": kind, "noise": noise, "recordings": len(keys), "fewer": 1 - a.sum() / b.sum(), "errors": b.sum(),
                        "spread": float((1 - a[draws].sum(1) / b[draws].sum(1)).std())})
    return out


def between(rows: list[dict]) -> float:
    """How much the gain really differs from recording to recording of one kind, after taking away the chance of the sentences (DerSimonian and Laird)."""
    q = freedom = scale = 0.0
    for kind in {r["kind"] for r in rows}:
        part = [r for r in rows if r["kind"] == kind]
        w, g = np.array([1 / r["spread"] ** 2 for r in part]), np.array([r["fewer"] for r in part])
        q += float((w * (g - (w * g).sum() / w.sum()) ** 2).sum())
        freedom += len(part) - 1
        scale += w.sum() - (w**2).sum() / w.sum()
    return math.sqrt(max(0.0, (q - freedom) / scale))


def spread_of_sets(system: str, base: str = "published") -> float:
    """Spread of the gain on the confirming set from drawing its sentences."""
    counts = Counts("confirming")
    a, b = counts.errors(system)["strong"], counts.errors(base)["strong"]
    return float((1 - a[counts.draws].sum(1) / b[counts.draws].sum(1)).std())


def chance(reached: float, own: float, noise: float, sentences: int = 299) -> float:
    """Probability of 10% or more on the closed test after `reached` on the confirming set.

    own: spread of the gain on the confirming set from its sentences. noise: spread between recordings. The strong noise of a set is about one half
    street, a third metro or bus and a sixth wind, on two recordings of each kind or, for the metro, one.
    """
    weights = np.array([0.52, 0.31, 0.17])
    confirming, closed = (noise * math.sqrt(float((weights**2 / np.array(n)).sum())) for n in ((2, 1, 2), (3, 3, 2)))
    total = math.sqrt(own**2 + confirming**2 + closed**2 + own**2 * sentences / CLOSED_SENTENCES)
    return 0.5 * (1 + math.erf((reached - OTHER_SENTENCES - GOAL) / total / math.sqrt(2)))


def main() -> None:
    system = sys.argv[1]
    rows = by_recording(system)
    for r in rows:
        print(f"{r['set']:10s} {r['kind']:7s} {r['noise']:34s} {r['recordings']:4d} recordings, {100 * r['fewer']:+5.1f}% fewer (spread {100 * r['spread']:.1f})")
    own, noise = spread_of_sets(system), between(rows)
    print(f"spread from the sentences {100 * own:.2f}, between noise recordings {100 * noise:.2f} percentage points")
    table = {f"{100 * k:.1f}": round(chance(k, own, noise), 2) for k in np.arange(0.09, 0.1501, 0.005)}
    print(json.dumps(table))
    for wanted in (0.5, 0.67, 0.75, 0.8):
        k = next((k for k in np.arange(0.09, 0.25, 0.001) if chance(k, own, noise) >= wanted), None)
        print(f"chance of {wanted:.0%}: at least {100 * k:.1f}% fewer errors on the confirming set")


if __name__ == "__main__":
    main()
