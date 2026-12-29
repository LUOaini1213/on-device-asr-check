"""The README holds the stored figures of the large model, and the stored figures are what the stored texts give."""
import copy
import re

import pytest

from asrcheck.sampling import ROOT
from large import closed, report


@pytest.fixture(scope="module")
def stored():
    return report.results()


def test_the_readme_holds_the_stored_figures(stored):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert report.fill(text, stored) == text
    assert len(re.findall(r"<!-- =v3\.", text)) >= 15 and all(f"<!-- {name} -->" in text for name in report.TABLES)


def test_the_stored_texts_give_the_closed_result():
    report.again(open_sets=False)  # the open sets take minutes; `python -m large.report --check` counts them too


def test_a_missed_mark_and_more_errors_are_said(stored):
    changed = copy.deepcopy(stored)
    marks = changed["closed"]["marks"]
    marks[next(iter(marks))] = False
    changed["closed"]["against the file as shipped"]["bus_strong"].update(fewer=-0.02, fewer_low=-0.05, fewer_high=0.01)
    rows = report.mark_table(changed)[1:]
    assert [r[-1] for r in rows] == ["**missed**", "**missed**"] + ["passed"] * 4  # the first is the goal in its older wording
    assert any("2.0% more (-5.0 to 1.0)" in cell for row in report.closed_table(changed) for cell in row)


def test_the_marks_in_the_table_stand_beside_their_own_answer(stored):
    """The order of the table's questions is the order in which the marks are judged."""
    names = list(stored["closed"]["marks"])
    for row, name in zip(report.mark_table(stored)[2:], names):
        assert (row[0] and name.startswith(row[0])) or name.startswith(("limit, mild" if "mild" in row[1] else "the training")), (row[1], name)


def test_a_model_that_was_not_measured_shows_no_figure(stored):
    table = report.setting_table(stored)
    assert table[2][-1] == "not measured" and table[1][1] == "22.1"
    assert closed.WORTH == 0.05 and closed.GOAL == 0.10
