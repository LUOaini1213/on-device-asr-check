"""What kind of errors: wrong, missing and extra characters, and where in the sentence they are. For the tuning set only.

    python -m large.errors start trial-0.0002 main-1-1.0 main-1-0.5
"""
import sys

from asrcheck.scoring import align
from asrcheck.textnorm import normalise
from large.score import references, texts_of
from tune import listen
from tune.noises import STRONG
from tune.paths import read_json

THIRDS = ("first third", "middle", "last third")


def lengths() -> dict[str, float]:
    return {c["clip"]: c["seconds"] for part in ("tuning", "test") for c in read_json(listen.LISTS / f"{part}.json")}


def kinds(texts: dict, said: dict, conditions, clips) -> dict[str, float]:
    """Shares of the reference characters. An extra character belongs to the place where it was put in."""
    found, units = {"sub": 0, "del": 0, "ins": 0}, 0
    places = [0, 0, 0]
    for c in conditions:
        for k in clips:
            at, n = 0, len(said[k])
            for kind, _, _ in align(said[k], normalise(texts[c, k])):
                if kind != "ok":
                    found[kind] += 1
                    places[min(2, 3 * at // n)] += 1
                at += kind != "ins"
            units += n
    return {**{k: round(100 * v / units, 1) for k, v in found.items()}, **{t: round(100 * v / (units / 3), 1) for t, v in zip(THIRDS, places)}}


def main() -> None:
    said, seconds = references(), lengths()
    half = sorted(seconds[k] for k in said)[len(said) // 2]
    groups = {"all": list(said), f"under {half:.0f} s": [k for k in said if seconds[k] < half], f"{half:.0f} s and more": [k for k in said if seconds[k] >= half]}
    for name in sys.argv[1:]:
        texts = texts_of(name)
        for c in STRONG:
            print(f"{name:14s} {c:14s}", kinds(texts, said, [c], groups["all"]), flush=True)
        for group, clips in list(groups.items())[1:]:
            print(f"{name:14s} {group:14s}", kinds(texts, said, STRONG, clips), flush=True)


if __name__ == "__main__":
    main()
