"""The third version without the heavy packages: noise, batches, label rules, the small copy, and the figures of the design."""
import json
import re

import numpy as np
import pytest

from asrcheck.mixing import RATE, speech_power
from asrcheck.scoring import resamples
from large import chance, data, english, judge, prepare, score, sets
from tune import data as second
from tune import lists, noises
from tune.paths import write_json


@pytest.fixture(scope="module")
def tables():
    """Small made-up recordings in place of the files on disk."""
    rng = np.random.default_rng(5)
    speech = data.Speech.__new__(data.Speech)
    lengths = [30000, 52000, 41000, 25000, 60000, 33000, 47000, 39000, 90000, 20000]
    voice = np.concatenate([np.where((np.arange(n) // 4000) % 2, 1, 0.01) * rng.normal(size=n) * 3000 for n in lengths])
    speech.samples = {"train": voice.astype(np.int16), "english": voice.astype(np.int16)[::-1]}
    speech.mandarin = len(lengths)
    speech.table = [{"start": int(s), "length": n, "tokens": [k + 1]} for k, (s, n) in enumerate(zip(np.r_[0, np.cumsum(lengths)[:-1]], lengths))]
    noise = data.Noise.__new__(data.Noise)
    noise.speech = speech
    noise.tables = {k: [["a", 0, 20000], ["b", 20000, 15000]] for k in ("places", "traffic", "wind", "points", "made")}
    noise.recipe = data.RECIPES["first"]
    noise.samples = {k: (rng.normal(size=35000) * 800).astype(np.int16) for k in noise.tables}
    return speech, noise


def strengths(tables, recipe: str, kind: str, monkeypatch, times: int = 60) -> list[float]:
    speech, noise = tables
    voice = speech.read(1)
    monkeypatch.setattr(data, "SECOND_NOISE", 0.0)
    monkeypatch.setattr(noise, "recipe", {"kinds": {kind: 1.0}, "hard": data.RECIPES[recipe]["hard"]})
    out = []
    for seed in range(times):
        added = noise.add(voice, np.random.default_rng(seed)) - voice
        out.append(10 * np.log10(speech_power(voice) / np.mean(added.astype(np.float64) ** 2)))
    return out


@pytest.mark.parametrize("kind", list(data.KINDS))
def test_noise_lands_at_a_strength_inside_the_range_of_its_kind(tables, monkeypatch, kind):
    found, (low, high) = strengths(tables, "first", kind, monkeypatch), data.RANGES[kind]
    assert low - 0.1 <= min(found) < low + 6 and high - 6 < max(found) <= high + 0.1


@pytest.mark.parametrize("kind", list(data.HARD_RANGES))
def test_the_hard_mixture_draws_six_in_ten_from_the_strong_noise(tables, monkeypatch, kind):
    found, (low, high) = np.array(strengths(tables, "hard", kind, monkeypatch, 300)), data.HARD_RANGES[kind]
    wide = data.RANGES[kind]
    assert found.min() >= min(low, wide[0]) - 0.1 and found.max() <= wide[1] + 0.1
    by_chance = (high - max(low, wide[0])) / (wide[1] - wide[0])  # share of the wide range that lies in the hard one
    assert abs(np.mean(found <= high + 0.05) - (0.6 + 0.4 * by_chance)) < 0.09


def test_street_traffic_is_a_kind_of_its_own_and_not_among_the_places(monkeypatch):
    def files(self):
        self.tables = {"places": [["TBUS-ch01", 0, 9], ["STRAFFIC-ch01", 9, 9]], "wind": [["session-0", 0, 9], ["made-0", 9, 9]], "points": [["p", 0, 9]]}
        self.samples = {k: np.zeros(18, dtype=np.int16) for k in self.tables}

    monkeypatch.setattr(second.Noise, "__init__", files)
    noise = data.Noise(None, "hard")
    assert noise.tables["places"] == [["TBUS-ch01", 0, 9]] and noise.tables["traffic"] == [["STRAFFIC-ch01", 9, 9]]
    assert noise.tables["wind"] == [["session-0", 0, 9]] and noise.tables["made"] == [["made-0", 9, 9]]


def test_the_mixtures_add_up_and_only_the_hard_one_has_traffic():
    for recipe in data.RECIPES.values():
        assert sum(recipe["kinds"].values()) == pytest.approx(1) and set(recipe["kinds"]) <= set(data.HARD_RANGES)
    assert "traffic" in data.RECIPES["hard"]["kinds"] and "traffic" not in data.RECIPES["first"]["kinds"]


def test_about_three_in_ten_sentences_stay_clean(tables):
    speech, noise = tables
    clean = 0
    for number in range(60):
        batch = data.make_batch(speech, noise, [3, 5], number)
        for k, i in enumerate((3, 5)):
            now, before = batch["audio"][k, :len(speech.read(i))].astype(np.float64), speech.read(i).astype(np.float64)
            scale = now @ before / (before @ before)
            clean += np.abs(now - scale * before).max() < 1e-3
            assert batch["noisy"][k] == (np.abs(now - scale * before).max() >= 1e-3)
    assert 24 <= clean <= 48


def test_a_batch_is_the_same_after_a_restart_and_differs_from_the_next(tables):
    speech, noise = tables
    first, again, other = (data.make_batch(speech, noise, [0, 4], n)["audio"] for n in (7, 7, 8))
    assert np.array_equal(first, again) and not np.array_equal(first, other)


def test_every_sentence_is_heard_once_and_no_batch_is_too_long(tables):
    speech, _ = tables
    batches = speech.batches(8.0)
    assert sorted(i for b in batches for i in b) == list(range(len(speech.table)))
    assert all(len(b) * max(speech.table[i]["length"] for i in b) / RATE <= 8.0 for b in batches if len(b) > 1)
    assert batches == speech.batches(8.0)


def test_every_fortieth_batch_has_english_words(tables):
    speech = data.Speech.__new__(data.Speech)
    speech.table, speech.mandarin = [{"start": 0, "length": 16000 + k} for k in range(260)], 250
    batches = speech.batches(3.1)
    kinds = [{i >= 250 for i in b} for b in batches]
    assert all(len(k) == 1 for k in kinds)
    assert [n for n, k in enumerate(kinds) if True in k] == list(range(39, len(batches), 40)) and len(batches) >= 80
    assert sorted(i for b, k in zip(batches, kinds) if True not in k for i in b) == list(range(250))


def test_three_passes_hold_every_sentence_three_times_in_another_order(tables):
    speech = data.Speech.__new__(data.Speech)
    speech.table, speech.mandarin = [{"start": 0, "length": 16000 + k} for k in range(60)], 60
    one, three = speech.batches(3.1), speech.batches(3.1, 3)
    assert three[:len(one)] == one and len(three) == 3 * len(one)
    assert sorted(i for b in three for i in b) == sorted(3 * list(range(60)))
    assert three[len(one):2 * len(one)] != one != three[2 * len(one):]


def test_only_english_words_of_the_sentence_count_as_right(tmp_path, monkeypatch):
    rows = [{"clip": "a", "reference": "他制作了一个 WiFi 门铃。"}, {"clip": "b", "reference": "摩尔多瓦 (Moldova) 的主要宗教"}]
    write_json(tmp_path / "english.json", rows)
    monkeypatch.setattr(english, "LISTS", tmp_path)
    assert english.right_words({"a": "他制作了一个 WIFI 门铃", "b": "摩尔多瓦的主要宗教"}) == {"written": 1, "right": 1}
    assert english.right_words({"a": "他制作了一个 WIFE WIFI WIFI", "b": "MOLDOVA 的 A"}) == {"written": 4, "right": 2}
    assert english.right_words({"a": "", "b": ""}) == {"written": 0, "right": 0}


def test_a_stream_can_start_in_the_middle(tables):
    speech, noise = tables
    batches = speech.batches(8.0)
    whole = list(data.stream(speech, noise, batches, 0, len(batches)))
    late = list(data.stream(speech, noise, batches, 2, len(batches)))
    assert [n for n, _ in late] == list(range(2, len(batches)))
    assert np.array_equal(whole[2][1]["audio"], late[0][1]["audio"])


def test_gusts_change_the_loudness_slowly_and_by_at_most_twelve_decibels():
    for seed in range(20):
        curve = 20 * np.log10(data.Noise.gusts(RATE * 6, np.random.default_rng(seed)))
        assert curve.max() - curve.min() <= data.GUST + 1e-6 and np.abs(np.diff(curve)).max() < 30 / RATE
    assert curve.max() - curve.min() > 1


def test_the_crowd_is_as_long_as_asked_and_not_silent(tables):
    _, noise = tables
    for seed in range(10):
        crowd = noise.crowd(70000, np.random.default_rng(seed))
        assert len(crowd) == 70000 and np.sqrt(np.mean(crowd[-8000:] ** 2)) > 0.01


def test_shares_and_ranges_are_the_ones_of_the_design():
    text = (lists.ROOT / "docs" / "design.md").read_text(encoding="utf-8").split("## 25.")[1].split("## 26.")[0]
    named = {"Places": "places", "Wind": "wind", "Single sounds": "points", "Voices": "voices"}
    rows = re.findall(r"\| (\w[\w ]*) \| (\d+)% \|[^\n]*\| (-?\d+) to \+(\d+) dB \|", text)
    assert {named[n]: int(s) / 100 for n, s, _, _ in rows} == data.KINDS
    assert {named[n]: (float(a), float(b)) for n, _, a, b in rows} == {k: data.RANGES[k] for k in data.KINDS}
    assert f"{round(100 * (1 - data.NOISY_SHARE))}% of the sentences stay as they are" in text
    assert "0.75 to 1.33 times" in text and data.SPEED == (0.75, 1.33) and data.SECOND_NOISE == second.SECOND_NOISE


@pytest.mark.parametrize("line,said", [
    ("SSB00050001.wav\t广 guang3 州 zhou1 女 nv3 大 da4", "广州女大"), ("SSB00050002.wav\t绿 lü4 花 huar1 儿", "绿花儿"),
    ("SSB00050003.wav\tK 歌 ge1", None), ("SSB00050004.wav\t三 san1 % 儿", None)])
def test_aishell3_lines(line, said):
    assert prepare.aishell3_text(line) == (line.split("\t")[0], said)


def test_one_recording_is_drawn_for_each_text():
    names = {f"r{k}": "天气很好" if k < 5 else f"第{'一二三四五'[k - 5]}句" for k in range(10)}
    drawn = prepare.one_of_each(names, 1)
    assert len(drawn) == 6 and drawn == prepare.one_of_each(names, 1)
    assert sorted(drawn.values()) == sorted(set(names.values()))


def test_numbers_and_words_count_as_the_same_sentence():
    assert prepare.plain("大约 2000 人。") == prepare.plain("大约两千人") == prepare.plain("大约二千人")
    assert prepare.plain("大约两千人") != prepare.plain("大约三千人")


# --- counting --------------------------------------------------------------------------------------------------------
def test_the_table_gives_differences_in_points_and_shares_with_their_intervals():
    units = np.array([20, 30, 50, 40])
    base = {c: np.array([4, 6, 10, 8]) for c in score.CONDITIONS}
    better = {c: v - np.array([1, 2, 3, 2]) if c in score.STRONG else v for c, v in base.items()}
    t = score.table("a", better, base, units, resamples(4, 2000, 1))
    assert t["quiet"]["gap"] == 0 and t["quiet"]["fewer"] == 0
    assert t["strong"]["gap"] == pytest.approx(-8 / 140) and t["strong"]["fewer"] == pytest.approx(8 / 28)
    assert t["strong"]["gap_low"] < t["strong"]["gap"] < t["strong"]["gap_high"] < 0
    assert t["seven"]["gap"] == pytest.approx(-8 / 140 * 3 / 7)


def test_a_missing_recording_is_not_counted_as_right():
    said = {"a": list("天气很好")}
    texts = {(c, "a"): "天气很好" for c in score.CONDITIONS}
    assert all(v.sum() == 0 for v in score.errors_of(texts, said).values())
    del texts["quiet", "a"]
    with pytest.raises(KeyError):
        score.errors_of(texts, said)


def test_the_published_texts_cover_all_tuning_sentences_and_the_new_test_is_apart():
    said, texts = score.references(), score.texts_of("published")
    assert len(said) == 292 and all((c, k) in texts for c in score.CONDITIONS for k in said)
    test = json.loads((prepare.LISTS / "test.json").read_text(encoding="utf-8"))
    assert len(test) == 250 == len({r["sentence"] for r in test}) and len({r["reader"] for r in test}) == 10
    old = {prepare.plain(c.get("reference") or c["text"]) for n in ("tuning", "test", "tuning_aishell", "aishell_test")
           for c in json.loads((lists.LISTS / f"{n}.json").read_text(encoding="utf-8"))}
    assert not old & {prepare.plain(r["reference"]) for r in test}
    assert {prepare.plain(r["reference"]) for r in test} <= prepare.kept_out()


def test_english_sentences_for_training_and_for_counting_are_different():
    count, train = (json.loads((english.LISTS / f"{n}.json").read_text(encoding="utf-8")) for n in ("english", "english_train"))
    assert not {prepare.plain(r["reference"]) for r in count} & {prepare.plain(r["reference"]) for r in train}
    assert not {r["file"] for r in count} & {r["file"] for r in train}


# --- second session: the sets and the rules --------------------------------------------------------------------------
def test_no_sentence_and_no_noise_recording_is_in_two_sets():
    found = sets.check()
    assert found["choosing sentences"] == 131 and found["confirming sentences"] == 299 and found["closed sentences"] == 250


@pytest.mark.parametrize("place,value", [("TRAINING_PLACES", (*sets.TRAINING_PLACES, "TMETRO")),
                                         ("STREET", {**sets.STREET, "choosing": (*sets.STREET["choosing"], sets.STREET["closed"][0])}),
                                         ("STREET", {**sets.STREET, "confirming": sets.STREET["confirming"][:1]})])
def test_a_shared_or_unlisted_recording_is_noticed(monkeypatch, place, value):
    monkeypatch.setattr(sets, place, value)
    with pytest.raises(AssertionError):
        sets.check()


def test_a_sentence_in_two_sets_is_noticed(tmp_path, monkeypatch):
    for path in sets.LISTS.glob("*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    rows, other = (json.loads((tmp_path / f"{n}.json").read_text(encoding="utf-8")) for n in ("choosing", "confirming"))
    rows[0]["reference"] = other[0]["reference"]
    write_json(tmp_path / "choosing.json", rows)
    monkeypatch.setattr(sets, "LISTS", tmp_path)
    with pytest.raises(AssertionError):
        sets.check()


def small_counts() -> judge.Counts:
    rows = [{"clip": f"c{k}", "sentence": str(k // 2), "reference": "天气很好"} for k in range(6)]
    return judge.Counts("choosing", rows)


def test_recordings_of_one_sentence_are_drawn_together():
    counts = small_counts()
    assert counts.units.tolist() == [8, 8, 8] and counts.draws.shape == (judge.ROUNDS, 3)
    base = {g: np.array([4.0, 4.0, 4.0]) for g in counts.groups}
    mine = {g: np.array([4.0, 2.0, 0.0]) for g in counts.groups}
    r = counts.compare(mine, base)["strong"]
    assert r["fewer"] == pytest.approx(0.5) and r["points"] == pytest.approx(-6 / 24)
    assert r["fewer_low"] == pytest.approx(0) and r["fewer_high"] == pytest.approx(1)


def result(strong=0.13, high=-0.001, quiet=0.0, mild=0.0) -> dict:
    return {"strong": {"fewer": strong, "high": high}, "quiet": {"points": quiet}, "mild": {"points": mild}}


@pytest.mark.parametrize("change,words,opens", [({}, 49, True), ({"strong": judge.GATE - 0.001}, 49, False), ({"high": 0.001}, 49, False),
                                                ({"quiet": 0.0031}, 49, False), ({"mild": 0.0031}, 49, False), ({}, 44, False), ({}, 45, True)])
def test_the_gate_opens_only_when_every_rule_is_kept(change, words, opens):
    r = result(**change)
    assert judge.gate(r, judge.limits(r, words, 49)) is opens


def test_the_choice_keeps_the_limits_and_prefers_the_simpler_one_when_two_are_alike():
    def r(strong, quiet=0.0, mild=0.0):
        return {"strong": {"rate": strong}, "quiet": {"points": quiet}, "mild": {"points": mild}}

    words = dict.fromkeys("abcde", 16)
    assert judge.pick({"a": r(0.200), "b": r(0.190)}, words, 16) == "b"
    assert judge.pick({"a": r(0.1908), "b": r(0.190)}, words, 16) == "a"
    assert judge.pick({"a": r(0.200), "b": r(0.190, quiet=0.004), "c": r(0.191, mild=0.004)}, words, 16) == "a"
    assert judge.pick({"a": r(0.200), "b": r(0.190)}, {**words, "b": 14}, 16) == "b"
    assert judge.pick({"a": r(0.200), "b": r(0.190)}, {**words, "b": 13}, 16) == "a"
    assert judge.pick({"a": r(0.200, quiet=0.01)}, words, 16) is None


def test_the_chance_rises_with_the_gain_and_falls_when_recordings_differ_more():
    assert chance.chance(0.105, 0.01, 0.02) == pytest.approx(0.5)  # half a point is taken off for other sentences
    grows = [chance.chance(k, 0.01, 0.02) for k in np.arange(0.08, 0.16, 0.01)]
    assert all(a < b for a, b in zip(grows, grows[1:]))
    assert chance.chance(0.13, 0.01, 0.05) < chance.chance(0.13, 0.01, 0.01)


def test_recordings_that_only_differ_by_chance_show_no_spread_of_their_own():
    rng = np.random.default_rng(8)
    alike = [{"kind": "street", "fewer": g, "spread": 0.02} for g in 0.10 + 0.02 * rng.normal(size=400)]
    apart = [{"kind": "street", "fewer": g, "spread": 0.02} for g in 0.10 + np.hypot(0.02, 0.05) * rng.normal(size=400)]
    assert chance.between(alike) < 0.012 and chance.between(apart) == pytest.approx(0.05, abs=0.01)


def test_the_sets_of_conditions_for_strong_and_mild_noise():
    assert sets.strong("choosing") == ("street_strong", "wind_strong") and sets.mild("choosing") == ("street_mild", "wind_mild")
    assert sets.strong("confirming") == ("street_strong", "metro_strong", "wind_strong") and len(sets.mild("confirming")) == 3


def test_the_stored_mixes_keep_strength_and_length():
    for name in sets.SETS:
        rows, clips = ([*json.loads((sets.LISTS / f).read_text(encoding="utf-8"))] for f in (f"mixing_{name}.json", f"{name}.json"))
        assert len(rows) == len(clips) * (len(sets.CONDITIONS[name]) - 1)
        assert {(r["condition"].split("_")[0], r["snr_db"]) for r in rows} == {(n, db) for n in {c.split("_")[0] for c in sets.CONDITIONS[name][1:]}
                                                                             for db in noises.LEVELS[n].values()}


# --- the setting for "nothing said" ------------------------------------------------------------------------------------
def last_layer(shared: bool = False):
    """A file that ends like the small model: weights, a bias, log-softmax."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    weights = numpy_helper.from_array(np.eye(4, dtype=np.float32), "w")
    bias = numpy_helper.from_array(np.array([0.5, -0.25, 0.0, 1.0], dtype=np.float32), "b")
    nodes = [helper.make_node("MatMul", ["x", "w"], ["m"]), helper.make_node("Add", ["b", "m"], ["a"]), helper.make_node("LogSoftmax", ["a"], ["log_probs"], axis=-1)]
    outputs = [helper.make_tensor_value_info("log_probs", TensorProto.FLOAT, [None, 4])]
    if shared:
        nodes.insert(0, helper.make_node("Add", ["x", "b"], ["other"], name="second user"))
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 4])], outputs, [weights, bias])
    return onnx.ModelProto.FromString(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8).SerializeToString())


def test_only_the_blank_is_lowered_and_by_the_given_amount():
    runtime = pytest.importorskip("onnxruntime")
    from large.blank import BLANK, lower

    x = np.random.default_rng(2).normal(size=(50, 4)).astype(np.float32)
    before, after = (runtime.InferenceSession(m.SerializeToString()).run(None, {"x": x})[0] for m in (last_layer(), lower(last_layer(), 1.5)))
    assert BLANK == 0
    np.testing.assert_allclose((after[:, :1] - after[:, 1:]) - (before[:, :1] - before[:, 1:]), -1.5, atol=1e-5)
    np.testing.assert_allclose(after[:, 1:2] - after[:, 2:], before[:, 1:2] - before[:, 2:], atol=1e-5)
    assert (after.argmax(1) == 0).sum() < (before.argmax(1) == 0).sum()


def test_a_bias_with_a_second_user_is_refused():
    pytest.importorskip("onnx")
    from large.blank import lower

    with pytest.raises(AssertionError, match="2 places"):
        lower(last_layer(shared=True), 1.0)
