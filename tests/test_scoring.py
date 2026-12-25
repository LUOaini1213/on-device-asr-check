import numpy as np

from asrcheck import scoring
from asrcheck.summary import extra_outside


def test_counts_each_kind_of_error():
    ref, hyp = list("今天天气很好"), list("今天气很好吗")
    assert scoring.count(ref, hyp) == {"sub": 0, "del": 1, "ins": 1, "errors": 2, "units": 6}
    assert scoring.count(list("需求和"), list("需求合"))["sub"] == 1
    assert scoring.count(list("你好"), [])["del"] == 2
    assert scoring.count(list("好"), list("好好好"))["errors"] == 2  # can pass 100%


def test_alignment_spells_out_both_texts():
    ref, hyp = list("他在听证会上说"), list("他听正会上都说了")
    path = scoring.align(ref, hyp)
    assert "".join(r for _, r, _ in path) == "".join(ref)
    assert "".join(h for _, _, h in path) == "".join(hyp)
    assert all((kind == "ok") == (r == h) for kind, r, h in path)


def test_rate_weighs_long_sentences_more():
    assert scoring.cer([1, 0], [2, 98]) == 0.01  # not the mean of 50% and 0%


def test_interval_holds_the_rate_and_shrinks_with_more_clips():
    rng = np.random.default_rng(1)
    units = rng.integers(20, 60, 400)
    errors = rng.binomial(units, 0.2)
    few = scoring.interval(errors[:40], units[:40], scoring.resamples(40, 2000, 1))
    many = scoring.interval(errors, units, scoring.resamples(400, 2000, 1))
    assert few[0] < 0.2 < few[1] and many[0] < scoring.cer(errors, units) < many[1]
    assert many[1] - many[0] < few[1] - few[0]


def test_interval_draws_whole_clips():
    # Ten clips, one all wrong: single characters would give a far narrower interval.
    low, high = scoring.interval([50] + [0] * 9, [50] * 10, scoring.resamples(10, 4000, 2))
    assert low == 0.0 and high >= 0.3


def test_difference_is_paired():
    units = np.full(50, 30)
    base = np.random.default_rng(3).integers(0, 20, 50)
    gap, low, high = scoring.paired_difference(base + 3, base, units, scoring.resamples(50, 1000, 4))
    assert abs(gap - 0.1) < 1e-9 and abs(low - 0.1) < 1e-9 and abs(high - 0.1) < 1e-9


def test_extra_words_outside_the_sentence():
    ref = list("今天天气很好")
    assert extra_outside(ref, list("谢谢今天天气很好")) == 2
    assert extra_outside(ref, list("今天天气很好再见")) == 2
    assert extra_outside(ref, list("今天天天气很好")) == 0  # inside the sentence
    assert extra_outside(ref, []) == 0


def test_interval_uses_the_same_weighting_as_the_rate():
    always_both = np.array([[0, 1]] * 50)
    assert scoring.interval([10, 0], [10, 90], always_both) == (0.1, 0.1)  # not (0.5, 0.5)
