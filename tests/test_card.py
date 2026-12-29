"""The laptop training: which sentence gets which lesson, and that a pause loses nothing. No model is needed."""
import json

import numpy as np
import pytest

from large import card


NAMES = ["a", "b", "c", "d", "e"]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(card, "FOLDER", tmp_path)
    for part, rows in enumerate(([(4, 3), (0, 2)], [(2, 5)])):  # (sentence, frames); every number says whose it is
        values = np.concatenate([np.full((frames, card.SIZE), 10 * i, dtype=np.float16) + np.arange(frames, dtype=np.float16)[:, None] for i, frames in rows])
        values.tofile(tmp_path / f"part-{part}.f16")
        (tmp_path / f"part-{part}.jsonl").write_text("".join(json.dumps({"i": i, "frames": f}) + "\n" for i, f in rows))
    return tmp_path


def test_each_sentence_gets_its_own_frames_and_the_rest_is_masked(folder):
    lessons = card.Lessons(NAMES, [{"name": n, "length": 640 * f} for n, f in zip(NAMES, (2, 9, 5, 9, 3))])
    assert lessons.missing == 2
    values, mask = lessons.batch([2, 1, 4], 4)
    assert mask.tolist() == [[True] * 4, [False] * 4, [True, True, True, False]]
    assert values[0, :, 0].tolist() == [20, 21, 22, 23] and values[2, :3, 5].tolist() == [40, 41, 42]
    assert not values[1].any() and not values[2, 3].any()


def test_the_processes_share_all_sentences_and_none_twice():
    table = [{"length": int(n)} for n in np.random.default_rng(3).integers(100, 9000, 103)]
    groups = card.by_length(table, 8)
    assert sorted(i for g in groups for i in g) == list(range(103))
    longest = [max(table[i]["length"] for i in g) for g in groups]
    assert longest == sorted(longest)


def test_a_sentence_left_out_of_the_training_does_not_shift_the_lessons(folder):
    """On 29 December the lessons were counted over all sentences and the training over those it keeps."""
    lessons = card.Lessons(NAMES, [{"name": n, "length": 640 * f} for n, f in (("a", 2), ("c", 5), ("e", 3))])
    values, mask = lessons.batch([0, 1, 2], 2)
    assert values[:, 0, 0].tolist() == [0, 20, 40] and mask.all() and lessons.missing == 0


def test_a_lesson_of_another_length_is_refused(folder):
    with pytest.raises(AssertionError, match="another length"):
        card.Lessons(NAMES, [{"name": "c", "length": 640 * 9}])
