"""Missing, wrongly written and extra characters in strong noise, from the stored texts.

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

SYSTEMS = {"choosing": ("published", "published-blank1.5", "main-1-int8", "main-1-int8-blank1", "small-published", "small-trained", "small-start", "small-labels", "small-taught", "small-taught-more", "small-aishell16", "small-mixed48", "small-main-1.0"),
           "closed": ("published", "published-blank1.5", "main-1-int8-blank1")}
NAMES = {"ok": "right", "del": "missing", "sub": "written wrongly", "ins": "extra"}


def kinds(name: str, systems: tuple[str, ...]) -> dict:
    said, out = Counts(name).said, {}
    for system in systems:
        texts, count = texts_of(name, system), collections.Counter()
        for condition in sets.strong(name):
            for clip, right in said.items():
                count.update(NAMES[step[0]] for step in align(right, normalise(texts[condition, clip])))
        units = len(sets.strong(name)) * sum(map(len, said.values()))
        out[system] = {k: round(count[k] / units, 5) for k in NAMES.values()}
    return out


def both() -> dict:
    return {name: kinds(name, systems) for name, systems in SYSTEMS.items()}


if __name__ == "__main__":
    found = both()
    if "--check" in sys.argv:
        assert found == read_json(RESULTS / "kinds.json"), "results/v3/kinds.json is not what the stored texts give"
    else:
        write_json(RESULTS / "kinds.json", found)
    for name, systems in found.items():
        for system, row in systems.items():
            print(f"{name:10s} {system:20s}", {k: f"{100 * v:.1f}%" for k, v in row.items()})
