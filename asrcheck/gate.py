"""The "please say it again" rule: stop a sentence when the model itself is unsure.

One threshold per model, chosen on the 30 threshold recordings only, then used unchanged on the
100 test recordings. Two simple rules are held against it (docs/design.md, section 8).
"""
import numpy as np

BAD = 0.30  # more than 30% of the characters wrong counts as badly recognised
MAX_FALSE_STOPS = 0.10  # share of good sentences that may be stopped while choosing the threshold


def choose_threshold(score: np.ndarray, bad: np.ndarray, allowed: float = MAX_FALSE_STOPS) -> float:
    """Stop when score < threshold. Catch the most bad ones with at most `allowed` good ones stopped."""
    score, bad = np.asarray(score, float), np.asarray(bad, bool)
    values = np.unique(score)
    options = np.concatenate([[values[0]], (values[1:] + values[:-1]) / 2, [values[-1] + 1e-6]])
    best, best_key = float(options[0]), (-1, 0.0)
    for threshold in options:
        stopped = score < threshold
        false_stops = stopped[~bad].mean() if (~bad).any() else 0.0
        if false_stops <= allowed:
            key = (int((stopped & bad).sum()), -threshold)  # on a tie, the lower threshold
            if key > best_key:
                best, best_key = float(threshold), key
    return best


def outcome(stopped: np.ndarray, bad: np.ndarray) -> dict:
    stopped, bad = np.asarray(stopped, bool), np.asarray(bad, bool)
    right = int((stopped & bad).sum())
    return {"recordings": len(bad), "bad": int(bad.sum()), "stopped": int(stopped.sum()),
            "stopped_bad": right, "stopped_good": int(stopped.sum()) - right,
            "caught_share": right / bad.sum() if bad.any() else None,
            "right_share": right / stopped.sum() if stopped.any() else None,
            "false_stop_share": float(stopped[~bad].mean()) if (~bad).any() else None}


def ranking(score: np.ndarray, bad: np.ndarray) -> float:
    """Chance that a random bad sentence scores lower than a random good one (0.5 is a coin)."""
    score, bad = np.asarray(score, float), np.asarray(bad, bool)
    low, high = score[bad], score[~bad]
    return float(((low[:, None] < high).sum() + 0.5 * (low[:, None] == high).sum()) / (len(low) * len(high)))


def lowest(score: np.ndarray, number: int) -> np.ndarray:
    """Stop exactly `number` recordings, those with the lowest score. On a tie the earlier one is stopped."""
    stopped = np.zeros(len(score), bool)
    stopped[np.argsort(score, kind="stable")[:number]] = True
    return stopped


def share_interval(flag: np.ndarray, base: np.ndarray, groups: np.ndarray, draws: np.ndarray) -> tuple[float, float]:
    """95% interval of sum(flag and base) / sum(base), drawing whole clips with all their conditions."""
    flag, base, groups = np.asarray(flag, bool), np.asarray(base, bool), np.asarray(groups)
    clips = draws.shape[1]
    top = np.bincount(groups, (flag & base).astype(float), clips)
    bottom = np.bincount(groups, base.astype(float), clips)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = top[draws].sum(axis=1) / bottom[draws].sum(axis=1)
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def share_difference_interval(flag_a, flag_b, base, groups, draws) -> tuple[float, float]:
    base, groups = np.asarray(base, bool), np.asarray(groups)
    clips = draws.shape[1]
    gap = (np.asarray(flag_a, float) - np.asarray(flag_b, float)) * base
    top, bottom = np.bincount(groups, gap, clips), np.bincount(groups, base.astype(float), clips)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = top[draws].sum(axis=1) / bottom[draws].sum(axis=1)
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)
