"""Missing, wrong and extra characters in strong noise, from the stored texts of the choosing set.

    python -m large.kinds            # writes results/v3/kinds.json
    python -m large.kinds --check
"""
import collections
import sys

from asrcheck.scoring import align
from asrcheck.textnorm import normalise
from large import sets
from large.judge import RESULTS, Counts, texts_of
from tune.paths import read_json, write_json

SYSTEMS = ("published", "published-blank1.5", "main-1-int8", "main-1-int8-blank1")
NAMES = {"ok": "right", "del": "missing", "sub": "wrong", "ins": "extra"}


def kinds(name: str = "choosing") -> dict:
    said = Counts(name).said
    out = {}
    for system in SYSTEMS:
        texts, count = texts_of(name, system), collections.Counter()
        for condition in sets.strong(name):
            for clip, right in said.items():
                count.update(NAMES[step[0]] for step in align(right, normalise(texts[condition, clip])))
        units = len(sets.strong(name)) * sum(map(len, said.values()))
        out[system] = {k: round(count[k] / units, 5) for k in NAMES.values()}
    return out


if __name__ == "__main__":
    found = kinds()
    if "--check" in sys.argv:
        assert found == read_json(RESULTS / "kinds.json"), "results/v3/kinds.json is not what the stored texts give"
    else:
        write_json(RESULTS / "kinds.json", found)
    for system, row in found.items():
        print(system, {k: f"{100 * v:.1f}%" for k, v in row.items()})
