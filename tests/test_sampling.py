import json

import pytest

from asrcheck import sampling


def row(number, file, text="早上好", seconds=5.0):
    return {"sentence": str(number), "file": file, "reference": text, "seconds": seconds, "reader": "female"}


def rows(first, count):
    return {str(n): [row(n, f"{n}-{k}.wav", f"句子{n}") for k in range(3)] for n in range(first, first + count)}


def test_committed_list_has_no_overlap():
    sampling.check(json.loads(sampling.CLIPS.read_text(encoding="utf-8")))


@pytest.mark.parametrize("key", ["file", "sentence", "reference", "sha256"])
def test_an_overlap_is_caught(key):
    clips = json.loads(sampling.CLIPS.read_text(encoding="utf-8"))
    test = next(c for c in clips if c["split"] == "test")
    next(c for c in clips if c["split"] == "threshold")[key] = test[key]
    with pytest.raises(AssertionError, match=key):
        sampling.check(clips)


def test_draw_is_repeatable_and_takes_one_recording_per_sentence():
    first = sampling.draw(rows(0, 200), rows(1000, 60))
    assert first == sampling.draw(rows(0, 200), rows(1000, 60))
    assert first != sampling.draw(rows(0, 200), rows(1000, 60), seed=1)
    sampling.check(first)


def test_names_in_brackets_and_long_recordings_are_left_out():
    table = {"1": [row(1, "a.wav", "摩尔多瓦 (Moldova) 的")], "2": [row(2, "b.wav", seconds=31)],
             "3": [row(3, "c.wav", "孩子（11 岁）")], "4": [row(4, "d.wav", "身穿 T 恤衫")]}
    assert sorted(sampling.eligible(table)) == ["3", "4"]
