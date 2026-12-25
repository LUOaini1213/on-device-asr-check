import math

import pytest

from asrcheck.compare import compare
from asrcheck.engines import confidence


def test_confidence_is_the_geometric_mean_of_the_probabilities():
    output = {"text": "你好", "logprobs": [math.log(0.9), math.log(0.4)]}
    assert confidence(output) == pytest.approx(0.6)  # the square root of 0.36, not the mean 0.65


def test_whisper_gives_the_mean_itself():
    assert confidence({"text": "你好", "mean_logprob": math.log(0.7)}) == pytest.approx(0.7)


@pytest.mark.parametrize("output", [
    {"text": "", "logprobs": []}, {"text": " ", "logprobs": [-0.1]}, {"text": "", "mean_logprob": None}])
def test_no_text_means_no_confidence(output):
    assert confidence(output) == 0.0


def test_a_second_run_is_held_against_the_saved_one():
    saved = [{"condition": "quiet", "clip": f"test-{n}", "text": "好", "confidence": 0.9} for n in range(3)]
    new = [dict(saved[1]), dict(saved[2], text="号", confidence=0.7)]
    assert compare(saved, new) == {"compared": 2, "of": 3, "same_text": 1, "largest_confidence_difference": 0.2}
