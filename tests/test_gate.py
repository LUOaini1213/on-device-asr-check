import numpy as np

from asrcheck import gate, scoring


def test_threshold_catches_the_most_bad_with_few_false_stops():
    score = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .96, .97])
    bad = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], bool)
    threshold = gate.choose_threshold(score, bad, 0.10)
    assert .2 < threshold < .3  # going on would stop good ones for nothing
    assert gate.outcome(score < threshold, bad)["stopped_bad"] == 2


def test_threshold_keeps_to_the_limit_on_good_sentences():
    score = np.linspace(0, 1, 100)
    bad = np.zeros(100, bool)
    bad[[50, 90]] = True
    threshold = gate.choose_threshold(score, bad, 0.10)
    assert (score[~bad] < threshold).mean() <= 0.10


def test_outcome_counts():
    out = gate.outcome([1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0])
    assert (out["stopped"], out["stopped_bad"], out["stopped_good"], out["bad"]) == (4, 2, 2, 3)
    assert out["caught_share"] == 2 / 3 and out["right_share"] == 1 / 2 and out["false_stop_share"] == 2 / 3


def test_ranking():
    assert gate.ranking([1, 2, 3, 4], [1, 1, 0, 0]) == 1.0
    assert gate.ranking([4, 3, 2, 1], [1, 1, 0, 0]) == 0.0
    assert gate.ranking([1, 1, 1, 1], [1, 0, 1, 0]) == 0.5


def test_lowest_stops_exactly_the_number_asked_for():
    assert gate.lowest([5, 1, 3, 1, 1], 2).tolist() == [False, True, False, True, False]  # a tie: the earlier ones
    assert gate.lowest(np.arange(5), 0).sum() == 0


def test_share_interval_draws_whole_clips():
    # 20 clips, 5 conditions each, all five alike: the interval must be as wide as for 20 values.
    groups = np.repeat(np.arange(20), 5)
    flag = np.repeat(np.arange(20) < 10, 5)
    draws = scoring.resamples(20, 4000, 5)
    low, high = gate.share_interval(flag, np.ones(100, bool), groups, draws)
    assert low <= 0.30 and high >= 0.70


def test_share_difference_of_equal_rules_is_zero():
    groups, flag = np.repeat(np.arange(10), 2), np.arange(20) % 3 == 0
    assert gate.share_difference_interval(flag, flag, np.ones(20, bool), groups, scoring.resamples(10, 500, 6)) == (0, 0)
