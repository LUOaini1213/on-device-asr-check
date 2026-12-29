"""Write the figures of the third version, the large model, into the README. None is typed by hand.

    python -m large.report            # fills the README from the stored results
    python -m large.report --check    # stops if the README or a stored result is not what the stored texts give

Blocks stand between <!-- v3-name --> and <!-- /v3-name -->, single figures between <!-- =v3.name --> and <!-- / -->.
"""
import re
import sys

from asrcheck.report import markdown, pct, points, span
from asrcheck.sampling import ROOT
from large import closed, kinds
from large.judge import RESULTS, Counts
from tune.paths import read_json

README = ROOT / "README.md"
CONDITIONS = {"strong": "**Strong noise, mean of the three**", "street_strong": "Street, strong", "bus_strong": "Bus, strong", "wind_strong": "Wind, strong",
              "mild": "Mild noise, mean of the three", "quiet": "No noise added"}
RUNS = {"start": ("The start, no training", "0"), "trial-first": ("Short trial", "15"), "trial-hard": ("The same with harder noise", "15"),
        "trial-open": ("The same, and the last part of the model learns too", "15"), "short-3": ("Other speech", "24"), "short-5": ("Other speech again", "24"),
        "average3-1.0": ("Mean of three of these runs", "63")}
SETTINGS = ("0", "0.5", "1", "1.5", "2")
KINDS = {"published": "Published, as shipped", "published-blank1.5": "Published, setting 1.5", "main-1-int8": "Trained further", "main-1-int8-blank1": "Trained further, setting 1"}


def results() -> dict:
    choosing = {p.stem: read_json(p) for p in sorted((RESULTS / "choosing").glob("*.json"))}
    return {"closed": read_json(RESULTS / "closed" / "result.json"), "confirming": read_json(RESULTS / "confirming" / "main-1-int8-blank1.json"),
            "confirming, best": read_json(RESULTS / "confirming" / "main-1-int8-blank1-against-published-blank1.5.json"), "choosing": choosing, "kinds": read_json(RESULTS / "kinds.json")}


def fewer(r: dict) -> str:
    """How many errors fewer, or more, in percent of the errors."""
    return f"{100 * abs(r['fewer']):.1f}% {'fewer' if r['fewer'] >= 0 else 'more'} ({span(r['fewer_low'], r['fewer_high'])})"


def gap(r: dict) -> str:
    return f"{100 * r['points']:+.2f} ({span(r['low'], r['high'], 2)})"


def closed_table(s: dict) -> list[list[str]]:
    shipped, best = s["closed"]["against the file as shipped"], s["closed"]["against the file with its best setting"]
    rows = [["Wrong characters", "Published, as shipped", "Published, setting 1.5", "**Trained further, setting 1**", "Points against as shipped", "Errors against as shipped", "Errors against setting 1.5"]]
    for c, label in CONDITIONS.items():
        rows.append([label, pct(shipped[c]["base"]), pct(best[c]["base"]), f"**{pct(shipped[c]['rate'])}**", gap(shipped[c]), fewer(shipped[c]), fewer(best[c])])
    return rows


def mark_table(s: dict) -> list[list[str]]:
    a, b, passed = s["closed"]["against the file as shipped"], s["closed"]["against the file with its best setting"], list(s["closed"]["marks"].values())
    said = [("L1", "Strong noise, against the published file as shipped", "at least 10% fewer errors, interval without zero", fewer(a["strong"])),
            ("L2", "No harm without noise", "at most +0.3 points", f"{gap(a['quiet'])} points"),
            ("", "No harm in mild noise", "at most +0.3 points", f"{gap(a['mild'])} points"),
            ("L3", "Strong wind alone (extra)", "fewer errors, interval without zero", fewer(a["wind_strong"])),
            ("", "Is the training itself worth it? Against the published file with its own best setting", "at least 5% fewer errors, interval without zero", fewer(b["strong"]))]
    assert len(said) == len(passed)
    return [["", "Question, fixed before the test was opened", "Needed", "Measured", ""], *([*row, "passed" if ok else "**missed**"] for row, ok in zip(said, passed))]


def run_table(s: dict) -> list[list[str]]:
    rows = [["Run", "Hours of speech heard", "Wrong characters in strong noise", "Errors against the start"]]
    base = s["choosing"]["trial-first"]["result"]["strong"]["base"]
    for name, (label, hours) in RUNS.items():
        r = None if name == "start" else s["choosing"][name]["result"]["strong"]
        rows.append([label, hours, pct(r["rate"] if r else base), fewer(r) if r else ""])
    return rows


def setting_table(s: dict) -> list[list[str]]:
    rows = [["Setting: taken from \"nothing said\"", *SETTINGS]]
    for name, label in (("published", "Published"), ("main-1-int8", "Trained further")):
        row = [label]
        for x in SETTINGS:
            key = name if x == "0" else f"{name}-blank{x}"
            found = s["choosing"][key]["result"]["strong"]["rate"] if key in s["choosing"] else s["choosing"]["main-1-int8"]["result"]["strong"]["base"] if key == "published" else None
            row.append(pct(found) if found else "not measured")
        rows.append(row)
    return rows


def kind_table(s: dict) -> list[list[str]]:
    return [["Characters in strong noise", "Right", "Missing", "Wrong", "Extra"], *([label, *(pct(s["kinds"][k][x]) for x in ("right", "missing", "wrong", "extra"))] for k, label in KINDS.items())]


TABLES = {"v3-closed": closed_table, "v3-marks": mark_table, "v3-runs": run_table, "v3-setting": setting_table, "v3-kinds": kind_table}


def figures(s: dict) -> dict[str, str]:
    out = {}
    named = {"closed": s["closed"]["against the file as shipped"], "worth": s["closed"]["against the file with its best setting"], "setting": s["closed"]["the setting alone, published file"],
             "gate": s["confirming"]["result"], "gate.worth": s["confirming, best"]["result"]}
    for name, result in named.items():
        for c, r in result.items():
            out |= {f"{name}.{c}.rate": pct(r["rate"]), f"{name}.{c}.base": pct(r["base"]), f"{name}.{c}.fewer": pct(abs(r["fewer"])), f"{name}.{c}.interval": span(r["fewer_low"], r["fewer_high"]),
                    f"{name}.{c}.points": f"{points(r['points'])} points ({span(r['low'], r['high'])})"}
    for part, both in s["closed"]["by recording place"].items():
        r = both[closed.SHIPPED]
        out[f"place.{part.replace(' ', '_')}"] = f"{pct(r['base'])} to {pct(r['rate'])}, {fewer(r)}"
    for system, row in s["kinds"].items():
        for kind, v in row.items():
            out[f"kinds.{system}.{kind}"] = pct(v)
    passed = list(s["closed"]["marks"].values())
    out |= {"marks.passed": str(sum(passed)), "marks.all": str(len(passed)), "english": f"{s['confirming']['english_right']} of the {s['confirming']['english_right_base']}"}
    return {f"v3.{k}": v for k, v in out.items()}


def fill(text: str, s: dict) -> str:
    text = re.sub(r"<!-- (v3-[a-z]+) -->.*?<!-- /\1 -->", lambda m: f"<!-- {m[1]} -->\n{markdown(TABLES[m[1]](s))}\n<!-- /{m[1]} -->", text, flags=re.S)
    values = figures(s)
    return re.sub(r"<!-- =(v3\.[\w.+-]+) -->.*?<!-- / -->", lambda m: f"<!-- ={m[1]} -->{values[m[1]]}<!-- / -->", text, flags=re.S)


def again() -> None:
    """The closed result once more from the stored texts. This is a check of the arithmetic, not another look with another model."""
    kept, counts = read_json(RESULTS / "closed" / "result.json"), Counts("closed")
    for key, mine, base in (("against the file as shipped", closed.OURS, closed.SHIPPED), ("against the file with its best setting", closed.OURS, closed.BEST),
                            ("the setting alone, published file", closed.BEST, closed.SHIPPED)):
        for group, r in counts.compare(counts.errors(mine), counts.errors(base)).items():
            assert all(abs(r[k] - kept[key][group][k]) < 1e-9 for k in r), f"{key}, {group}: another figure"
    assert kinds.kinds() == read_json(RESULTS / "kinds.json"), "results/v3/kinds.json is not what the stored texts give"


def main() -> None:
    text = README.read_text(encoding="utf-8")
    filled = fill(text, results())
    if "--check" in sys.argv:
        again()
        assert filled == text, "the README does not hold the stored figures"
        print("README and stored texts agree")
        return
    README.write_text(filled, encoding="utf-8", newline="\n")
    print(len(re.findall(r"<!-- =v3\.", text)), "figures and", len(TABLES), "tables written")


if __name__ == "__main__":
    main()
