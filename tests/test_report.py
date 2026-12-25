"""The pages and the committed summary must equal a fresh calculation from the saved outputs."""
import json
import re

import pytest

from asrcheck import report, summary
from asrcheck.sampling import ROOT


@pytest.fixture(scope="module")
def fresh():
    return json.loads(json.dumps(summary.build()))


def test_summary_is_what_the_saved_outputs_give(fresh):
    assert json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8")) == fresh


@pytest.mark.parametrize("page,figures", [("docs/first_version.md", 60), ("README.md", 5)])
def test_numbers_of_the_first_version_come_from_the_summary(fresh, page, figures):
    text = (ROOT / page).read_text(encoding="utf-8")
    assert report.fill(text, fresh) == text
    assert len(re.findall(r"<!-- =(?!v2\.)", text)) >= figures


def test_all_25_cells_have_a_rate_inside_its_interval(fresh):
    cells = [c for model in fresh["error_rates"].values() for c in model.values()]
    assert len(cells) == 25
    assert all(c["low"] <= c["cer"] <= c["high"] for c in cells)
    assert all(c["wrong"] + c["missing"] + c["extra"] == c["errors"] for c in cells)


def test_compression_cost_has_the_right_sign(fresh):
    row = report.compression_table(fresh)[1]
    total = fresh["compression"]["zipformer"]["conditions"]["all five"]
    assert total["added"] == pytest.approx(total["cer_compressed"] - total["cer_original"], abs=2.1e-4)  # three rounded figures
    assert report.points(total["added"]) + " points" in row[2]


def test_equal_stops_compares_like_with_like(fresh):
    for r in fresh["repeat_rule"].values():
        equal = r["loudness_same_number_of_stops"]
        assert equal["stopped"] == r["confidence"]["stopped"]
        assert r["random_same_share"]["caught_share_for_loudness_stops"] == pytest.approx(r["loudness"]["stopped"] / 500)


def test_table_kinds_add_up_to_the_compressed_encoder(fresh):
    files = json.loads(summary.SOUND.read_text(encoding="utf-8"))["model_files"]
    for family, kinds in fresh["encoder_tables_mb"].items():
        encoder = next(size for name, size in files[f"{family}-int8"].items() if name.startswith("encoder")) / 1e6
        assert 0.98 * encoder < sum(kinds.values()) < encoder


def test_ten_pairs_are_current():
    clips, outputs = summary.load()
    assert (ROOT / "results" / "ten_pairs.md").read_text(encoding="utf-8") == summary.ten_pairs(clips, outputs)


def test_statements_in_the_text_still_hold(fresh):
    """Sentences in docs/first_version.md that carry no figure of their own."""
    small = ("zipformer-int8", "conformer-int8", "whisper-small-int8")
    for condition in summary.CONDITIONS:
        everything = [m for m in fresh["order"][condition] if m in small]
        assert everything == [m for m in fresh["order_without_digits_or_latin"][condition] if m in small]
        assert everything[-1] == "whisper-small-int8"  # most errors in every condition
    rates = [fresh["error_rates"][m][c]["cer"] for m in small for c in ("street_strong", "metro_strong")]
    assert 0.19 < min(rates) and max(rates) < 0.35  # "a fifth to a third"
    total = fresh["compression"]["zipformer"]["conditions"]["all five"]
    assert total["low"] < 0 < total["high"]  # "no measurable difference"
    assert fresh["compression"]["conformer"]["conditions"]["all five"]["low"] > 0
    gap = fresh["gaps"]["streaming_minus_conformer"]
    assert gap["quiet"]["low"] > 0 and gap["street_strong"]["low"] > 0 and gap["street_mild"]["low"] > 0
    assert gap["metro_strong"]["low"] < 0 and gap["metro_mild"]["low"] < 0  # "may be chance"
    assert all(r["caught_more_than_loudness"]["low"] > 0 for r in fresh["repeat_rule"].values())
    # "also when both stop the same number"
    assert all(r["loudness_same_number_of_stops"]["low"] > 0 for r in fresh["repeat_rule"].values())
    assert all(r["loudness"]["stopped"] < r["confidence"]["stopped"] for r in fresh["repeat_rule"].values())  # "stops fewer"
    cut = fresh["silence_cut"]
    assert cut["metro_strong"]["high"] < 0 and cut["metro_strong"]["extra_cut"] < 0.2 * cut["metro_strong"]["extra_whole"]
    assert cut["quiet"]["low"] < 0 < cut["quiet"]["high"]  # "changed little"
    made_up = fresh["extra_outside_the_sentence"]["whisper-small-int8"]["metro_strong"]
    assert made_up["most_in_one"] > 0.5 * made_up["characters"]
    streaming, whole = (fresh["error_rates"][m] for m in small[:2])
    assert [c for c in summary.CONDITIONS if whole[c]["cer"] > streaming[c]["cer"]] == ["metro_mild"]  # "four of the five"
    assert fresh["model_mb"]["conformer-int8"] < fresh["model_mb"]["zipformer-int8"]
    assert fresh["speed"]["conformer-int8"]["median"] < 0.6 * fresh["speed"]["zipformer-int8"]["median"]  # "about half"
