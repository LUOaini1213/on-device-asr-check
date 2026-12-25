"""Character error rate, its interval, and the alignment used to mark wrong characters."""
import numpy as np


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, str, str]]:
    """Cheapest edit path as (kind, ref unit, hyp unit); kind is ok, sub, del or ins."""
    rows, cols = len(ref) + 1, len(hyp) + 1
    cost = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        cost[i][0] = i
    for j in range(cols):
        cost[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost[i][j] = min(cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
                             cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    path, i, j = [], rows - 1, cols - 1
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            path.append(("ok" if ref[i] == hyp[j] else "sub", ref[i], hyp[j]))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            path.append(("del", ref[i], ""))
        else:
            j -= 1
            path.append(("ins", "", hyp[j]))
    return path[::-1]


def count(ref: list[str], hyp: list[str]) -> dict:
    kinds = [kind for kind, _, _ in align(ref, hyp)]
    out = {kind: kinds.count(kind) for kind in ("sub", "del", "ins")}
    return dict(out, errors=sum(out.values()), units=len(ref))


def cer(errors, units) -> float:
    """All wrong characters over all reference characters, so long sentences weigh more."""
    return float(np.sum(errors) / np.sum(units))


def resamples(clips: int, times: int, seed: int) -> np.ndarray:
    """Which clips are drawn in each bootstrap round. Reused, so differences stay paired."""
    return np.random.default_rng(seed).integers(0, clips, size=(times, clips))


def interval(errors, units, draws: np.ndarray) -> tuple[float, float]:
    errors, units = np.asarray(errors), np.asarray(units)
    values = errors[draws].sum(axis=1) / units[draws].sum(axis=1)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def paired_difference(errors_a, errors_b, units, draws: np.ndarray) -> tuple[float, float, float]:
    """CER of a minus CER of b on the same clips, with its 95% interval."""
    a, b, units = np.asarray(errors_a), np.asarray(errors_b), np.asarray(units)
    low, high = interval(a - b, units, draws)
    return cer(a - b, units), low, high
