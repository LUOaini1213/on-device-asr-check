"""The README and the committed summary must equal a fresh calculation from the saved outputs."""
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


def test_readme_numbers_come_from_the_summary(fresh):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert report.fill(text, fresh) == text
    assert len(re.findall(r"<!-- =", text)) >= 10


def test_all_25_cells_have_a_rate_inside_its_interval(fresh):
    cells = [c for model in fresh["error_rates"].values() for c in model.values()]
    assert len(cells) == 25
    assert all(c["low"] <= c["cer"] <= c["high"] for c in cells)
    assert all(c["wrong"] + c["missing"] + c["extra"] == c["errors"] for c in cells)


def test_compression_cost_has_the_right_sign(fresh):
    row = report.compression_table(fresh)[1]
    total = fresh["compression"]["zipformer"]["conditions"]["all five"]
    assert total["added"] == pytest.approx(total["cer_compressed"] - total["cer_original"], abs=1e-4)
    assert report.points(total["added"]) + " points" in row[2]


def test_ten_pairs_are_current():
    clips, outputs = summary.load()
    assert (ROOT / "results" / "ten_pairs.md").read_text(encoding="utf-8") == summary.ten_pairs(clips, outputs)
