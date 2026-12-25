"""The second version without the heavy packages: lists, noise mixing, compression arithmetic, scoring, marks."""
import json

import numpy as np
import pytest

from asrcheck.mixing import RATE, speech_power
from tune import data, denoise, export, lists, noises, score


# --- lists -----------------------------------------------------------------------------------------------------------
def test_committed_lists_do_not_overlap():
    found = lists.check()
    assert found["test"] == 199 and found["tuning"] == 93 and found["aishell_test"] == 500


@pytest.mark.parametrize("name,field", [("train_fleurs", "text"), ("tuning", "sentence"), ("train_aishell", "reader")])
def test_an_overlap_is_noticed(name, field, tmp_path, monkeypatch):
    for path in lists.LISTS.glob("*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    rows = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
    test = json.loads((tmp_path / "test.json").read_text(encoding="utf-8"))
    if field == "text":
        plain = next(c for c in test if lists.label(c["reference"]))
        rows[0]["text"] = lists.label(plain["reference"])
    elif field == "sentence":
        rows[0]["sentence"] = test[0]["sentence"]
    else:
        rows[0]["reader"] = json.loads((tmp_path / "tuning_aishell.json").read_text(encoding="utf-8"))[0]["reader"]
    (tmp_path / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(lists, "LISTS", tmp_path)
    with pytest.raises(AssertionError):
        lists.check()


@pytest.mark.parametrize("written,said", [
    ("他将在 2016 年参加总统竞选。", "他将在二零一六年参加总统竞选"),
    ("93% 的人口接入了互联网", "百分之九十三的人口接入了互联网"),
    ("大约 2000 人", "大约两千人"), ("1200 人", "一千二百人"), ("那是 2 月 3 日", "那是二月三日"),
    ("共有 2 人受伤", None), ("GMT 今天", None), ("西经 35° 以东", None), ("公元 1100 年", None)])
def test_training_labels_are_what_was_said(written, said):
    assert lists.label(written) == said


# --- noise -----------------------------------------------------------------------------------------------------------
class Tables:
    """Small made-up recordings in place of the files on disk."""

    def __init__(self):
        rng = np.random.default_rng(3)
        self.speech = data.Speech.__new__(data.Speech)
        lengths = [30000, 52000, 41000, 25000, 60000, 33000, 47000, 39000]
        voice = np.concatenate([np.where((np.arange(n) // 4000) % 2, 1, 0.01) * rng.normal(size=n) * 3000 for n in lengths])
        starts = np.r_[0, np.cumsum(lengths)[:-1]]
        self.speech.samples = voice.astype(np.int16)
        self.speech.table = [{"start": int(s), "length": n, "tokens": [k + 1]} for k, (s, n) in enumerate(zip(starts, lengths))]
        self.noise = data.Noise.__new__(data.Noise)
        self.noise.tables = {k: [["a", 0, 20000], ["b", 20000, 15000]] for k in data.KINDS}
        self.noise.samples = {k: (rng.normal(size=35000) * 800).astype(np.int16) for k in data.KINDS}


@pytest.fixture(scope="module")
def tables():
    return Tables()


def test_noise_lands_at_a_strength_inside_the_range_of_its_kind(tables, monkeypatch):
    voice = tables.speech.read(1)
    monkeypatch.setattr(data, "SECOND_NOISE", 0.0)
    for kind, (low, high) in data.RANGES.items():
        monkeypatch.setattr(data, "KINDS", {kind: 1.0})
        found = []
        for seed in range(40):
            added = tables.noise.add(voice, np.random.default_rng(seed)) - voice
            found.append(10 * np.log10(speech_power(voice) / np.mean(added.astype(np.float64)**2)))
        assert low - 0.1 <= min(found) < low + 6 and high - 6 < max(found) <= high + 0.1


def test_shares_and_ranges_are_the_ones_of_the_design():
    text = (lists.ROOT / "docs" / "design.md").read_text(encoding="utf-8")
    for kind, name in (("places", "Places"), ("points", "Single sounds"), ("wind", "Wind")):
        row = next(line for line in text.splitlines() if line.startswith(f"| {name} |") and "Voice" not in line)
        low, high = data.RANGES[kind]
        assert f"| {100 * data.KINDS[kind]:.0f}% |" in row and row.endswith(f"| {low:.0f} to +{high:.0f} dB |")
    assert f"noise is added to {100 * data.NOISY_SHARE:.0f}% of the sentences" in text


def test_both_runs_see_the_same_sentences_in_the_same_order_at_the_same_loudness(tables, monkeypatch):
    rows = [0, 3, 5, 7]
    clean = data.make_batch(tables.speech, None, rows, 2, 9)
    monkeypatch.setattr(data, "NOISY_SHARE", 0.0)
    silent = data.make_batch(tables.speech, tables.noise, rows, 2, 9)
    assert np.array_equal(clean["audio"], silent["audio"]) and clean["tokens"] == silent["tokens"] == [[1], [4], [6], [8]]
    monkeypatch.setattr(data, "NOISY_SHARE", 1.0)
    noisy = data.make_batch(tables.speech, tables.noise, rows, 2, 9)
    assert all(not np.allclose(a, b) for a, b in zip(clean["audio"], noisy["audio"]))
    assert np.array_equal(noisy["audio"], data.make_batch(tables.speech, tables.noise, rows, 2, 9)["audio"])


def test_a_pass_holds_every_sentence_once_and_batches_fit(tables, monkeypatch):
    monkeypatch.setattr(data, "BATCH_SECONDS", 8)
    first, second = tables.speech.batches(0), tables.speech.batches(1)
    assert sorted(i for b in first for i in b) == list(range(8)) and first != second
    for batch in first:
        assert max(tables.speech.table[i]["length"] for i in batch) * len(batch) / RATE <= 8


def test_an_interrupted_pass_goes_on_with_the_same_batches(tables, monkeypatch):
    monkeypatch.setattr(data, "BATCH_SECONDS", 8)
    whole = list(data.stream(tables.speech, tables.noise, 1, 0))
    rest = list(data.stream(tables.speech, tables.noise, 1, 2))
    assert [n for n, _ in rest] == [n for n, _ in whole][2:]
    assert all(np.array_equal(a["audio"], b["audio"]) for (_, a), (_, b) in zip(whole[2:], rest))


def test_tuning_and_test_never_share_a_piece_of_the_metro():
    (_, tuned), (tested, _) = noises.METRO_SECONDS["tuning"], noises.METRO_SECONDS["test"]
    assert tuned <= tested
    for split, (low, high) in noises.METRO_SECONDS.items():
        rows = [r for r in json.loads((lists.LISTS / f"mixing_{split}.json").read_text(encoding="utf-8")) if r["condition"] == "metro_mild"]
        assert rows and all(f"TMETRO {low}-{high} s" == r["noise"] and 0 <= r["from_s"] < high - low for r in rows)


def test_tuning_and_test_use_different_street_and_wind_recordings():
    names = {split: {r["noise"] for r in json.loads((lists.LISTS / f"mixing_{split}.json").read_text(encoding="utf-8"))
                     if not r["condition"].startswith("metro")} for split in ("tuning", "test")}
    assert not names["tuning"] & names["test"] and len(names["test"]) == 6


# --- compression -----------------------------------------------------------------------------------------------------
def test_the_repair_changes_no_probability_and_leaves_smaller_rounding_errors():
    rng = np.random.default_rng(0)
    table = rng.normal(scale=0.3, size=(16, 400)) + rng.normal(scale=9, size=(16, 1))  # a large part all characters share
    sound = rng.normal(size=(5, 16))

    def softmax(x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def in_256_steps(x):
        step = np.abs(x).max() / 127
        return np.round(x / step) * step

    want = softmax(sound @ table)
    assert np.allclose(softmax(sound @ export.centre(table)), want)
    before = np.abs(softmax(sound @ in_256_steps(table)) - want).sum()
    after = np.abs(softmax(sound @ in_256_steps(export.centre(table))) - want).sum()
    assert after < before / 5


def test_a_mix_with_the_filter_keeps_the_share_that_was_asked_for():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert np.allclose(denoise.blend(a, b, 0.25), [0.75, 0.25]) and np.allclose(denoise.blend(a, b, 1.0), b)


# --- score and marks -------------------------------------------------------------------------------------------------
def made_up(trained=0.20, control=0.25, published=0.25, quiet=0.0, aishell=0.0, small=0.0, filtered=0.0):
    """Errors of 60 sentences of 100 characters, with rates that are known."""
    rng = np.random.default_rng(5)
    units, base = np.full(60, 1000), rng.integers(-60, 60, 60)
    base -= int(base.sum()) // 60

    def rows(strong, calm, other):
        return {**{c: np.round(1000 * (strong if c in score.STRONG else calm) + base).astype(int) for c in score.CONDITIONS},
                "aishell": np.round(1000 * other + base).astype(int)}

    errors = {"trained-int8": rows(trained, 0.08 + quiet, 0.08 + aishell), "control-int8": rows(control, 0.08, 0.08),
              "published-int8": rows(published, 0.08, 0.08), "trained-fp32": rows(trained - small, 0.08 + quiet - small, 0.08),
              "trained-4bit": rows(trained, 0.08, 0.08), "zipformer-int8": rows(0.2, 0.08, 0.08), "mixed": rows(trained - filtered, 0.08 + quiet, 0.08)}
    errors["noisy-8-int8"] = errors["trained-int8"]
    return score.Scores(errors, units, units, rounds=400)


SIZES = {"trained-int8": 26.0, "trained-4bit": 18.0}


def test_fewer_errors_is_a_share_of_the_errors_not_points():
    fewer = made_up(trained=0.20, published=0.25).fewer("trained-int8", "published-int8", score.STRONG)
    assert fewer["share"] == pytest.approx(0.2, abs=0.01) and fewer["low"] <= fewer["share"] <= fewer["high"]


def test_strong_noise_is_the_mean_of_the_three_strong_conditions():
    s = made_up()
    want = np.mean([s.rate("trained-int8", c)["cer"] for c in ("street_strong", "metro_strong", "wind_strong")])
    assert s.rate("trained-int8", score.STRONG)["cer"] == pytest.approx(want)


def test_a_rate_is_wrong_characters_over_all_characters():
    found = made_up(trained=0.20).rate("trained-int8", "quiet")
    assert found["cer"] == pytest.approx(0.08, abs=0.002) and found["low"] <= found["cer"] <= found["high"] < 0.12


def test_all_marks_pass_when_they_should():
    found = score.marks(made_up(filtered=0.02), SIZES, "mixed")
    assert {k: v["passed"] for k, v in found.items()} == dict.fromkeys("ABCDEFGH", True)


@pytest.mark.parametrize("mark,change,sizes", [
    ("A", dict(trained=0.22), SIZES), ("B", dict(control=0.20), SIZES), ("C", dict(quiet=0.006), SIZES),
    ("D", dict(aishell=0.012), SIZES), ("E", dict(small=0.006), SIZES), ("E", {}, {**SIZES, "trained-int8": 27.1}),
    ("F", dict(small=0.011), SIZES), ("F", {}, {**SIZES, "trained-4bit": 19.2}), ("G", dict(filtered=0.009), SIZES), ("H", dict(trained=0.212), SIZES)])
def test_a_missed_mark_is_called_missed(mark, change, sizes):
    assert score.marks(made_up(**change), sizes, "mixed")[mark]["passed"] is False


def test_main_mark_needs_an_interval_without_zero():
    s = made_up(trained=0.20, published=0.25)
    wild = np.zeros(60, dtype=int)
    wild[0] = 1000 * 60 * 0.05
    for c in score.STRONG:  # the same gain, but all of it in one sentence
        s.errors["published-int8"][c] = s.errors["trained-int8"][c] + wild
    found = score.marks(s, SIZES, "mixed")["A"]
    assert found["share"] > 0.15 and found["passed"] is False
