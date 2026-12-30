"""Write the figures of the third version, the large model, into the README. None is typed by hand.

    python -m large.report            # fills the README from the stored results
    python -m large.report --check    # stops if the README or a stored result is not what the stored texts give

Blocks stand between <!-- v3-name --> and <!-- /v3-name -->, single figures between <!-- =v3.name --> and <!-- / -->.
"""
import re
import sys
from statistics import median

from asrcheck.report import markdown, pct, points, span
from asrcheck.sampling import ROOT
from large import closed, kinds
from large.judge import RESULTS, Counts, right_words
from tune.paths import read_json

README = ROOT / "README.md"
CONDITIONS = {"strong": "**Strong noise, mean of the three**", "street_strong": "Street, strong", "bus_strong": "Bus, strong", "wind_strong": "Wind, strong",
              "mild": "Mild noise, mean of the three", "quiet": "No noise added"}
RUNS = {"start": ("The start, no training", "0"), "trial-first": ("Short trial", "15"), "trial-hard": ("The same with harder noise", "15"),
        "trial-open": ("The same, and the last part of the model learns too", "15"), "short-3": ("Other speech", "24"), "short-5": ("Other speech again", "24"),
        "average3-1.0": ("Mean of three of these runs", "63")}
SETTINGS = ("0", "0.5", "1", "1.5", "2")
KINDS = {"published": "Published, as shipped", "published-blank1.5": "Published, setting 1.5", "main-1-int8-blank1": "Trained further, setting 1"}


def results() -> dict:
    choosing = {p.stem: read_json(p) for p in sorted((RESULTS / "choosing").glob("*.json"))}
    return {"closed": read_json(RESULTS / "closed" / "result.json"), "confirming": read_json(RESULTS / "confirming" / "main-1-int8-blank1.json"),
            "confirming, best": read_json(RESULTS / "confirming" / "main-1-int8-blank1-against-published-blank1.5.json"), "choosing": choosing, "missed": {n: read_json(RESULTS / "confirming" / f"{n}.json") for n in ("main-1-int8", "average3-1.0-int8")}, "kinds": read_json(RESULTS / "kinds.json"),
            "small": read_json(RESULTS / "confirming" / "small-main-25-against-small-published.json"),
            "speed": {name: read_json(RESULTS / "speed" / f"{name}.json") for name in KINDS}, "speed, version 2": read_json(RESULTS.parent / "v2" / "speed" / "xasr-480-int8.json")}


def number(value: float) -> str:
    return f"{100 * value:.1f}"


def fewer(r: dict) -> str:
    """How many errors fewer, or more, in percent of the errors."""
    return f"{100 * abs(r['fewer']):.1f}% {'fewer' if r['fewer'] >= 0 else 'more'} ({span(r['fewer_low'], r['fewer_high'])})"


def gap(r: dict) -> str:
    return f"{100 * r['points']:+.2f} ({span(r['low'], r['high'], 2)})"


def closed_table(s: dict) -> list[list[str]]:
    shipped, best = s["closed"]["against the file as shipped"], s["closed"]["against the file with its best setting"]
    rows = [["Errors per 100 characters", "Published, setting 1.5", "**Trained further, setting 1**", "**Best setting on both sides**", "Published, as shipped", "Against the file as shipped", "The same in points"]]
    for c, label in CONDITIONS.items():
        rows.append([label, number(best[c]["base"]), f"**{number(shipped[c]['rate'])}**", fewer(best[c]), number(shipped[c]["base"]), fewer(shipped[c]), gap(shipped[c])])
    return rows


def mark_table(s: dict) -> list[list[str]]:
    a, b, passed = s["closed"]["against the file as shipped"], s["closed"]["against the file with its best setting"], list(s["closed"]["marks"].values())
    said = [("L1", "The goal as worded on 29 December, before the test was opened: against the published file as shipped", "at least 10% fewer errors, interval without zero", fewer(a["strong"])),
            ("L2", "No harm without noise", "at most +0.3 points", f"{gap(a['quiet'])} points"),
            ("", "No harm in mild noise", "at most +0.3 points", f"{gap(a['mild'])} points"),
            ("L3", "Strong wind alone (extra)", "fewer errors, interval without zero", fewer(a["wind_strong"])),
            ("", "Is the training itself worth it? Against the published file with its own best setting", "at least 5% fewer errors, interval without zero", fewer(b["strong"]))]
    assert len(said) == len(passed)
    older = b["strong"]["fewer"] >= closed.GOAL and b["strong"]["high"] < 0
    return [["", "Question", "Needed", "Measured", ""],
            ["", "**The goal as it was first worded: the same treatment for both files, here the best setting for each**", "at least 10% fewer errors, interval without zero", fewer(b["strong"]), "passed" if older else "**missed**"],
            *([*row, "passed" if ok else "**missed**"] for row, ok in zip(said, passed))]


def run_table(s: dict) -> list[list[str]]:
    rows = [["Run", "Hours of speech heard", "Errors per 100 characters in strong noise", "Against the start"]]
    base = s["choosing"]["trial-first"]["result"]["strong"]["base"]
    for name, (label, hours) in RUNS.items():
        r = None if name == "start" else s["choosing"][name]["result"]["strong"]
        rows.append([label, hours, number(r["rate"] if r else base), fewer(r) if r else ""])
    return rows


def setting_table(s: dict) -> list[list[str]]:
    rows = [["Setting: taken from \"nothing said\"", *SETTINGS]]
    for name, label in (("published", "Published"), ("main-1-int8", "Trained further")):
        row = [label]
        for x in SETTINGS:
            key = name if x == "0" else f"{name}-blank{x}"
            found = s["choosing"][key]["result"]["strong"]["rate"] if key in s["choosing"] else s["choosing"]["main-1-int8"]["result"]["strong"]["base"] if key == "published" else None
            row.append(number(found) if found else "not measured")
        rows.append(row)
    return rows


def kind_table(s: dict) -> list[list[str]]:
    kinds_of = ("right", "missing", "written wrongly", "extra")
    return [["Of 100 characters in strong noise, closed test", "Right", "Missing", "Written wrongly", "Extra"], *([label, *(number(s["kinds"]["closed"][k][x]) for x in kinds_of)] for k, label in KINDS.items())]


# hours of speech, share of FLEURS in what was heard (every 40th batch holds FLEURS sentences with English words, in every run), hours heard
SMALL_RUNS = {"small-start": ("The published small model", "", "", ""), "small-labels": ("16 hours of version 2", "16", "47%", "48"), "small-taught": ("The same, with the large model as a teacher", "16", "47%", "48"),
              "small-taught-more": ("The same, the teacher counts three times as much", "16", "47%", "48"), "small-aishell16": ("Control: FLEURS only in the English sentences", "16", "2%", "48"),
              "small-mixed48": ("Control: more different sentences", "48", "7%", "48"), "small-main-1.0": ("Main run: all of the speech", "150", "7%", "300")}


def small_table(s: dict) -> list[list[str]]:
    rows = [["Small model, 32-bit", "Hours of speech", "Hours heard", "of these FLEURS", "Errors, strong noise", "Missing", "Written wrongly", "Extra", "Errors, no noise"]]
    base = s["choosing"]["small-labels-against-small-start"]["result"]
    for name, (label, speech, share, heard) in SMALL_RUNS.items():
        r, k = None if name == "small-start" else s["choosing"][f"{name}-against-small-start"]["result"], s["kinds"]["choosing"][name]
        rows.append([label, speech, heard, share, *(number(r[c]["rate"] if r else base[c]["base"]) for c in ("strong",)), *(number(k[x]) for x in ("missing", "written wrongly", "extra")), number(r["quiet"]["rate"] if r else base["quiet"]["base"])])
    return rows


def speed_table(s: dict) -> list[list[str]]:
    rows = [["Laptop processor, two threads", "Computing for one second of sound, three passes", "Used by other programs meanwhile", "First character after", "Memory after use", "Highest memory"]]
    for name, label in KINDS.items():
        m = s["speed"][name]
        took, others, memory = [p["time_per_audio_second"] for p in m["passes"]], [p["load_by_others_pct"] for p in m["passes"]], m["memory_added_mb"]
        rows.append([label, f"{min(took):.3f} to {max(took):.3f} s", f"{min(others):.0f} to {max(others):.0f}%", f"{m['first_character_s']:.2f} s", f"{memory['after_use']} MB", f"{memory['peak']} MB"])
    return rows


TABLES = {"v3-speed": speed_table, "v3-small": small_table, "v3-closed": closed_table, "v3-marks": mark_table, "v3-runs": run_table, "v3-setting": setting_table, "v3-kinds": kind_table}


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
    for name, systems in s["kinds"].items():
        for system, row in systems.items():
            for kind, v in row.items():
                out[f"kinds.{name}.{system}.{kind.replace(' ', '_')}"] = number(v)
    saved = {c: -named["closed"][c]["points"] for c in ("street_strong", "bus_strong", "wind_strong")}
    out |= {"street.share": pct(saved["street_strong"] / sum(saved.values()), 0), "pedestrian.after": number(s["closed"]["by recording place"]["pedestrian areas"][closed.SHIPPED]["rate"])}
    for c, r in s["small"]["result"].items():
        out |= {f"small.{c}.fewer": pct(abs(r["fewer"])), f"small.{c}.interval": span(r["fewer_low"], r["fewer_high"]), f"small.{c}.base": number(r["base"]), f"small.{c}.rate": number(r["rate"])}
    out["main.more"] = pct(-s["choosing"]["small-main-1.0-against-small-labels"]["result"]["strong"]["fewer"])
    out |= {"small.english": str(s["small"]["english_right"]), "small.english.base": str(s["small"]["english_right_base"])}
    for name in SMALL_RUNS:
        if name != "small-start":
            out[f"repeat.{name}"] = pct(s["choosing"][f"{name}-against-small-start"]["result"]["strong"]["fewer"])
    for name in ("main-1-int8", "average3-1.0-int8"):
        out[f"missed.{name}"] = pct(s["missed"][name]["result"]["strong"]["fewer"])
    for name, m in {**s["speed"], "version2": s["speed, version 2"]}.items():
        out[f"speed.{name}"] = f"{median(p['time_per_audio_second'] for p in m['passes']):.3f}"
    out |= {f"speed.once.{k}": str(v) for k, v in s["speed"]["main-1-int8-blank1"]["memory_loaded_once_mb"].items()}
    passed = list(s["closed"]["marks"].values())
    out |= {"marks.passed": str(sum(passed)), "marks.all": str(len(passed)), "english": f"{s['confirming']['english_right']} of the {s['confirming']['english_right_base']}"}
    return {f"v3.{k}": v for k, v in out.items()}


def fill(text: str, s: dict) -> str:
    text = re.sub(r"<!-- (v3-[a-z]+) -->.*?<!-- /\1 -->", lambda m: f"<!-- {m[1]} -->\n{markdown(TABLES[m[1]](s))}\n<!-- /{m[1]} -->", text, flags=re.S)
    values = figures(s)
    return re.sub(r"<!-- =(v3\.[\w.+-]+) -->.*?<!-- / -->", lambda m: f"<!-- ={m[1]} -->{values[m[1]]}<!-- / -->", text, flags=re.S)


def recount(name: str, counts: Counts, seen: dict) -> int:
    """Every stored result of an open set once more from the stored texts."""
    files = sorted((RESULTS / name).glob("*.json"))
    for path in files:
        kept = read_json(path)
        system, base = path.stem.split("-against-")[0], kept["base"]
        for s in (system, base):
            if s not in seen:
                seen[s] = (counts.errors(s), right_words(name, s))
        for group, r in counts.compare(seen[system][0], seen[base][0]).items():
            assert all(abs(r[k] - kept["result"][group][k]) < 1e-9 for k in r), f"{path.name}, {group}: another figure"
        assert (kept["english_right"], kept["english_right_base"]) == (seen[system][1], seen[base][1]), f"{path.name}: another count of English words"
    return len(files)


def again(open_sets: bool = True) -> None:
    """All results once more from the stored texts. For the closed test this is a check of the arithmetic, not another look with another model."""
    if open_sets:
        print({name: recount(name, Counts(name), {}) for name in ("choosing", "confirming")}, "stored results of the open sets counted again", flush=True)
    kept, counts = read_json(RESULTS / "closed" / "result.json"), Counts("closed")
    for key, mine, base in (("against the file as shipped", closed.OURS, closed.SHIPPED), ("against the file with its best setting", closed.OURS, closed.BEST),
                            ("the setting alone, published file", closed.BEST, closed.SHIPPED)):
        for group, r in counts.compare(counts.errors(mine), counts.errors(base)).items():
            assert all(abs(r[k] - kept[key][group][k]) < 1e-9 for k in r), f"{key}, {group}: another figure"
    assert kinds.both() == read_json(RESULTS / "kinds.json"), "results/v3/kinds.json is not what the stored texts give"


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
