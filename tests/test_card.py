"""The laptop training: which sentence gets which lesson, and that a pause loses nothing. No model is needed."""
import json

import numpy as np
import pytest

from large import card


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(card, "FOLDER", tmp_path)
    for part, rows in enumerate(([(4, 3), (0, 2)], [(2, 5)])):  # (sentence, frames); every number says whose it is
        values = np.concatenate([np.full((frames, card.SIZE), 10 * i, dtype=np.float16) + np.arange(frames, dtype=np.float16)[:, None] for i, frames in rows])
        values.tofile(tmp_path / f"part-{part}.f16")
        (tmp_path / f"part-{part}.jsonl").write_text("".join(json.dumps({"i": i, "frames": f}) + "\n" for i, f in rows))
    return tmp_path


def test_each_sentence_gets_its_own_frames_and_the_rest_is_masked(folder):
    lessons = card.Lessons(5)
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
