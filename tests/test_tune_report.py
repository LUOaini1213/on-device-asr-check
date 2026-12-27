"""The README, the chart and the page of the second version must equal a fresh calculation from the saved outputs."""
import json
import re

import pytest

from asrcheck.sampling import ROOT
from asrcheck.textnorm import normalise
from tune import chart, report, score
from tune.paths import RESULTS, read_json


@pytest.fixture(scope="module")
def fresh():
    return json.loads(json.dumps(score.build()))


def test_summary_and_chart_are_what_the_saved_outputs_give(fresh):
    assert read_json(RESULTS / "summary.json") == fresh
    assert (ROOT / "docs" / "trained.svg").read_text(encoding="utf-8") == chart.readme_svg(fresh["error_rates"])


def test_readme_figures_come_from_the_summary(fresh):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert report.fill(text, fresh) == text
    assert len(re.findall(r"<!-- =v2\.", text)) >= 25 and all(f"<!-- {name} -->" in text for name in report.TABLES)


def test_a_missed_mark_is_written_as_missed(fresh):
    changed = json.loads(json.dumps(fresh))
    for mark in changed["marks"].values():
        mark["passed"] = False
    rows = report.mark_table(changed)[1:]
    assert len(rows) == 8 and all(row[-1] == "**missed**" for row in rows)
    for mark in changed["marks"].values():
        mark["passed"] = True
    assert all(row[-1] == "passed" for row in report.mark_table(changed)[1:])


def test_every_system_heard_every_recording(fresh):
    for name in fresh["error_rates"]:
        rows = score.rows_of(name)
        assert len(rows) == 7 * 199 + 500, name


def test_printed_figures_are_rounded_once(fresh):
    """9.646% is 9.6%. Kept as 0.0965 it was printed as 9.7%."""
    units = sum(len(normalise(c["reference"])) for c in score.lists()[0])
    for name in ("noisy-8-int8", "zipformer-int8"):
        share = score.errors_of(name)["quiet"].sum() / units
        assert report.pct(fresh["error_rates"][name]["quiet"]["cer"]) == f"{100 * share:.1f}%"


def test_rates_lie_inside_their_intervals(fresh):
    for rates in fresh["error_rates"].values():
        assert all(c["low"] <= c["cer"] <= c["high"] for c in rates.values())


def test_the_page_shows_the_saved_outputs():
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_live", ROOT / "tools" / "build_live.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    text = (ROOT / "docs" / "live" / "clips.js").read_text(encoding="utf-8")
    assert json.loads(text[len("window.CLIPS = "):].rstrip().rstrip(";")) == build.data()
    assert all((ROOT / "docs" / "live" / "clips" / c["file"]).exists() for c in build.data()["clips"])


def test_no_word_from_outside_the_project():
    """Nothing about places on the author's disk, and no model or data file by accident."""
    for path in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"), *(ROOT / "tune").glob("*.py"), *(ROOT / "scripts").glob("*.py")]:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"[A-Z]:[\\/](Users|asr_work)|/c/Users", text), path.name
