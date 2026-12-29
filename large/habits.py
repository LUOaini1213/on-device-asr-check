"""Where does the trained model drift to? A look at the texts of the tuning set only; no speech model is needed.

    python -m large.habits published main-1-int8

1. Do its wrong characters look like the sentences of the training corpus? Every wrong character that a system wrote in strong noise gets the
   probability it has, after the character before it, in AISHELL-1 and in FLEURS training sentences. The higher the first against the second, the
   more the guesses follow the training corpus. The right texts are shown beside it.
2. Are short and long sentences, and the two halves of the tuning set (noise near the training, other noise), changed alike?
"""
import collections
import math
import sys

import numpy as np

from asrcheck.scoring import align, count
from asrcheck.textnorm import normalise
from large.errors import lengths
from large.score import references, texts_of
from tune import lists as second
from tune.noises import STRONG
from tune.paths import read_json

SMOOTH = 0.4  # weight of the single character beside the pair


class Pairs:
    """Characters and pairs of characters of a list of sentences."""

    def __init__(self, sentences: list[str]):
        self.one, self.two = collections.Counter(), collections.Counter()
        for s in sentences:
            units = ["^", *normalise(s)]
            self.one.update(units)
            self.two.update(zip(units, units[1:]))
        self.all = sum(self.one.values())

    def __call__(self, before: str, now: str) -> float:
        """log2 of the probability of a character after another one."""
        single = (self.one[now] + 0.5) / (self.all + 5000)
        pair = self.two[before, now] / self.one[before] if self.one[before] else 0.0
        return math.log2(SMOOTH * single + (1 - SMOOTH) * pair)


def wrong_and_right(texts: dict, said: dict) -> tuple[list, list]:
    """(character before, character) for the replaced and extra ones that were written, and for those that were right."""
    wrong, right = [], []
    for c in STRONG:
        for k in said:
            before = "^"
            for kind, _, wrote in align(said[k], normalise(texts[c, k])):
                if kind != "del":
                    (right if kind == "ok" else wrong).append((before, wrote))
                    before = wrote
    return wrong, right


def main() -> None:
    said, seconds = references(), lengths()
    fleurs = sorted({r["text"] for r in read_json(second.LISTS / "train_fleurs.json")})
    aishell = sorted(set(second.aishell_transcripts().values()))
    units = sum(map(len, fleurs))
    order, picked, n = np.random.default_rng(1).permutation(len(aishell)), [], 0
    for i in order:  # as many characters as FLEURS has, so that the two tables are equally sharp
        if n >= units:
            break
        picked.append(aishell[i])
        n += len(aishell[i])
    like_aishell, like_fleurs = Pairs(picked), Pairs(fleurs)
    errors = {}
    for name in sys.argv[1:]:
        texts = texts_of(name)
        wrong, right = wrong_and_right(texts, said)
        lean = {label: np.mean([like_aishell(*p) - like_fleurs(*p) for p in rows]) for label, rows in (("wrong", wrong), ("right", right))}
        print(f"{name:14s} wrong characters written {len(wrong)}; lean towards AISHELL in bits: wrong {lean['wrong']:+.3f}, right {lean['right']:+.3f}")
        errors[name] = {k: sum(count(said[k], normalise(texts[c, k]))["errors"] for c in STRONG) for k in said}
    base, half = sys.argv[1], sorted(seconds[k] for k in said)[len(said) // 2]
    groups = {f"under {half:.0f} s": lambda k: seconds[k] < half, f"{half:.0f} s and more": lambda k: seconds[k] >= half,
              "93 sentences, noise near the training": lambda k: k.startswith("tune"), "199 sentences, other noise": lambda k: k.startswith("new")}
    for label, inside in groups.items():
        keys = [k for k in said if inside(k)]
        u, draws = sum(len(said[k]) for k in keys), np.random.default_rng(2).integers(0, len(keys), (5000, len(keys)))
        a = np.array([errors[base][k] for k in keys])
        for name in sys.argv[2:]:
            b = np.array([errors[name][k] for k in keys])
            low, high = np.percentile(1 - b[draws].sum(1) / a[draws].sum(1), [2.5, 97.5])
            print(f"{label:38s} {base} {100 * a.sum() / u / 3:.2f}%, {name} {100 * b.sum() / u / 3:.2f}%: {100 * (1 - b.sum() / a.sum()):+.1f}% fewer ({100 * low:+.1f} to {100 * high:+.1f})")


if __name__ == "__main__":
    main()
