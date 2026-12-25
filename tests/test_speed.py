import pytest

from asrcheck.speed import heard_times, visible_times


def test_first_text_waits_for_sound_and_for_computing():
    steps = [[0.4, 0.05, 0], [0.8, 0.05, 1], [1.2, 0.05, 3]]
    assert visible_times(steps) == (pytest.approx(0.85), pytest.approx(1.25))
    assert heard_times(steps) == (0.8, 1.2)


def test_a_slow_chunk_holds_up_the_next_one():
    steps = [[0.4, 0.7, 0], [0.8, 0.1, 1]]  # ready at 1.1, then 0.1 more
    assert visible_times(steps)[0] == pytest.approx(1.2)


def test_last_time_is_the_last_change_of_text():
    steps = [[0.4, 0.0, 1], [0.8, 0.0, 2], [1.2, 0.0, 2]]
    assert heard_times(steps) == (0.4, 0.8)


def test_nothing_written():
    assert heard_times([[0.4, 0.1, 0]])[0] is None
