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


def test_a_wrong_speed_or_memory_figure_is_noticed(stored):
    """Every row, and every single figure of this part, is changed once by hand in the README."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    found = re.search(r"<!-- v3-speed -->\n(.*?)<!-- /v3-speed -->", text, flags=re.S)
    table = found[1]
    rows = [[cell.strip() for cell in line.split("|")[2:-1]] for line in table.splitlines()[2:]]
    assert len(rows) == 3
    for system, cells in zip(("published", "published-blank1.5", "main-1-int8-blank1"), rows):
        m = stored["speed"][system]
        took, others = (sorted(p[k] for p in m["passes"]) for k in ("time_per_audio_second", "load_by_others_pct"))
        assert m["system"] == system and len(took) == 3 and others[-1] <= 10  # "were repeated"
        shown = [float(x) for cell in cells for x in re.findall(r"[\d.]+", cell)]
        assert shown == pytest.approx([took[0], took[-1], round(others[0]), round(others[-1]), m["first_character_s"], m["memory_added_mb"]["after_use"], m["memory_added_mb"]["peak"]], abs=0.00051)
    spots = [m.start(1) for m in re.finditer(r"<!-- =v3\.speed\.[\w.-]+ -->(\d)", text)] + [found.start(1) + m.start(1) for m in re.finditer(r"\| (\d)", table)]
    assert len(spots) == 7 + 15
    for at in spots:
        wrong = text[:at] + str((int(text[at]) + 1) % 10) + text[at + 1:]
        assert report.fill(wrong, stored) == text != wrong


def test_what_is_said_about_speed_and_memory(stored):
    published, best, ours = (stored["speed"][n] for n in ("published", "published-blank1.5", "main-1-int8-blank1"))
    earlier = stored["speed, version 2"]
    took = {m["system"]: sorted(p["time_per_audio_second"] for p in m["passes"])[1] for m in (published, best, ours, earlier)}
    assert abs(took[ours["system"]] / took[earlier["system"]] - 1) < 0.05 and all(abs(took[ours["system"]] / t - 1) < 0.15 for t in took.values())  # "about as fast"
    assert max(p["load_by_others_pct"] for p in earlier["passes"]) < min(p["load_by_others_pct"] for p in published["passes"])  # "when the laptop was quieter"
    for m in (best, ours):  # "nearly twice as high", and not because of the setting
        assert 1.6 < m["memory_added_mb"]["peak"] / published["memory_added_mb"]["peak"] < 2
        assert abs(m["memory_loaded_once_mb"]["peak"] / published["memory_added_mb"]["peak"] - 1) < 0.1
