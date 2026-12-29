"""Write the figures of the second version into the README. None is typed by hand.

Blocks stand between <!-- v2-name --> and <!-- /v2-name -->, single figures between <!-- =v2.name --> and <!-- / -->.
"""
import re

from asrcheck.report import markdown, pct, points, span

RUNS = {"noisy-8-int8": "8 passes", "noisy-16-int8": "16 passes"}
NAMES = {"noisy-16-int8": "Trained here on noise, 16 passes, 8-bit", "noisy-8-int8": "Trained here on noise, 8 passes, 8-bit",
         "control-int8": "Control: the same 8 passes without noise, 8-bit",
         "published-int8": "Same model as published, 8-bit (compressed here)", "xasr-480-int8": "X-ASR 480 ms, 8-bit",
         "zipformer-int8": "Streaming Zipformer of the first version, 8-bit", "conformer-int8": "Conformer, 8-bit, waits for the end of the sentence"}
CONDITIONS = {"quiet": "No noise added", "street_mild": "Street, mild", "street_strong": "Street, strong", "metro_mild": "Metro, mild",
              "metro_strong": "Metro, strong", "wind_mild": "Wind, mild", "wind_strong": "Wind, strong"}
FILTERS = {"gtcrn": "GTCRN", "dpdfnet2": "DPDFNet2"}
OTHERS = {"publisher-int8": "The publisher's own 8-bit file", "published-int8": "Published weights, 8-bit, repaired here", "trained-fp32": "Trained here, 32-bit",
          "trained-int8": "Trained here, 8-bit", "trained-4bit": "Trained here, 4-bit", "trained-int8-320": "Trained here, 8-bit, 320 ms steps",
          "published-int8-320": "Published weights, 8-bit, repaired here, 320 ms steps"}


def cell(found: dict) -> str:
    return f"{pct(found['cer'])} ({span(found['low'], found['high'])})"


def gap(found: dict, unit: str = " points") -> str:
    return f"{points(found['points'])}{unit} ({span(found['low'], found['high'])})"


def passes(s: dict) -> int:
    """How long the chosen model was trained."""
    return {"noisy": 8, "noisy-long": 16}[s["choices"]["run"]["chosen"]]


def fine(found: dict) -> str:
    """Two decimals, for differences that lie close to a limit."""
    return f"{100 * found['points']:+.2f} points ({span(found['low'], found['high'], 2)})"


def error_table(s: dict) -> list[list[str]]:
    rows = [["Wrong characters, 95% interval in brackets", "File", "Mean of the three strong noises", *CONDITIONS.values(), "AISHELL-1, other quiet speech"]]
    for name, label in {**NAMES, s["filter"]["name"]: f"The chosen model with a noise filter in front ({FILTERS[s['filter']['chosen'].rsplit('-', 1)[0]]}, {s['filter']['chosen'].rsplit('-', 1)[1]}% filtered sound)"}.items():
        if name not in s["error_rates"]:
            continue
        r = s["error_rates"][name]
        if name in RUNS and RUNS[name] == f"{passes(s)} passes":
            label = f"**{label}** (chosen)"
        size = s["megabytes"].get(name)
        rows.append([label, f"{size:.0f} MB" if size else f"{s['megabytes']['trained-int8'] + s['megabytes'][s['filter']['chosen'].rsplit('-', 1)[0]]:.0f} MB",
                     cell(r["strong"]), *(cell(r[c]) for c in CONDITIONS), cell(r["aishell"])])
    return rows


def file_table(s: dict) -> list[list[str]]:
    rows = [["File", "Size", "Mean of all seven conditions", "No noise added", "Mean of the three strong noises"]]
    for name, label in OTHERS.items():
        r = s["error_rates"][name]
        rows.append([label, f"{s['megabytes'][name]:.1f} MB", cell(r["seven"]), cell(r["quiet"]), cell(r["strong"])])
    return rows


def verdict(passed: bool) -> str:
    return "passed" if passed else "**missed**"


def mark_table(s: dict) -> list[list[str]]:
    m = s["marks"]

    def half(mark: dict) -> str:
        return f"{fine(mark)}, {verdict(mark['errors_passed'])}; {mark['megabytes']:.1f} MB, {verdict(mark['size_passed'])}"

    return [["", "Question, fixed before training", "Needed", "Measured", ""],
            ["A", "Trained against published model, strong noise (closed test, FLEURS sentences like 45% of the training speech)", "15% fewer errors, interval without zero",
             f"{pct(m['A']['share'])} fewer ({span(m['A']['low'], m['A']['high'])}); {points(m['A']['gap_points'])} points ({span(m['A']['gap_low'], m['A']['gap_high'])})", verdict(m["A"]["passed"])],
            ["B", "Is it the noise? 8 passes with against 8 passes without", "fewer errors, interval without zero", gap(m["B"]), verdict(m["B"]["passed"])],
            ["C", "No harm without noise", "at most +0.5 points", fine(m["C"]), verdict(m["C"]["passed"])],
            ["D", "No forgetting: 500 AISHELL-1 sentences", "at most +1.0 points", fine(m["D"]), verdict(m["D"]["passed"])],
            ["E", "8-bit against 32-bit", "at most +0.5 points and 27 MB", half(m["E"]), verdict(m["E"]["passed"])],
            ["F", "4-bit against 32-bit", "at most +1.0 points and 19 MB", half(m["F"]), verdict(m["F"]["passed"])],
            ["G", "Noise filter in front", "at least 1 point fewer in strong noise, quiet at most +0.5",
             f"{gap(m['G'])}; quiet {points(m['G']['quiet_points'])} ({span(m['G']['quiet_low'], m['G']['quiet_high'])})", verdict(m["G"]["passed"])],
            ["H", "Against the 199 MB file, strong noise", "at most +1.0 points", gap(m["H"]), verdict(m["H"]["passed"])]]


def diagnosis_table(s: dict) -> list[list[str]]:
    d = s["diagnosis"]

    def fewer(cell: dict) -> str:
        return f"{pct(cell['noisy, share fewer'], 0)} fewer: {pct(cell['published'])} to {pct(cell['noisy'])}"

    return [["", "No noise added", "Noise recordings from the training", "Noise recordings the model never heard"],
            *([label, *(fewer(d[f"{key} sentences, {what}"]) for what in ("quiet", "known noise", "new noise"))]
              for key, label in (("known", "93 recordings from the training"), ("new", "93 recordings of new sentences")))]


def speed_table(s: dict) -> list[list[str]]:
    names = {"trained-int8": "Trained here, 8-bit", "trained-4bit": "Trained here, 4-bit", "trained-int8-320": "Trained here, 8-bit, 320 ms steps",
             "zipformer-int8": "Streaming Zipformer of the first version", "conformer-int8": "Conformer", "xasr-480-int8": "X-ASR 480 ms",
             "filter-gtcrn": "Noise filter GTCRN alone", "filter-dpdfnet2": "Noise filter DPDFNet2 alone"}
    rows = [["Laptop processor, two threads", "Computing for one second of sound", "First character after"]]
    for name, label in names.items():
        m = s["speed"][name]
        first = m.get("first_character_s")
        rows.append([label, f"{m['median']:.3f} s{' *' if m['provisional'] else ''}", f"{first:.1f} s" if first else ("the whole sentence" if name == "conformer-int8" else "")])
    return rows


TABLES = {"v2-diagnosis": diagnosis_table, "v2-speed": speed_table, "v2-errors": error_table, "v2-files": file_table, "v2-marks": mark_table}


def figures(s: dict) -> dict[str, str]:
    out = {}
    for name, rates in s["error_rates"].items():
        key = "filter" if name == s["filter"]["name"] else name
        for condition, found in rates.items():
            out[f"{key}.{condition}"] = pct(found["cer"])
    for name, gaps in s["gaps"].items():
        for condition, found in gaps.items():
            out[f"{name}.{condition}"] = gap(found)
            out[f"{name}.{condition}.size"] = f"{abs(100 * found['points']):.1f}"
            out[f"{name}.{condition}.interval"] = span(*sorted((abs(found["low"]), abs(found["high"]))))
    for name, found in s["fewer"].items():
        out |= {f"{name}": pct(found["share"], 0), f"{name}.interval": span(found["low"], found["high"], 0),
                f"{name}.interval.zh": span(found["low"], found["high"], 0).replace(" to ", "% 到 ") + "%"}
    for name, size in s["megabytes"].items():
        out[f"{name}.mb"] = f"{size:.0f}"
        out[f"{name}.mb1"] = f"{size:.1f}"
    for name, level in s["voice_band_snr_db"].items():
        out[f"band.{name}"] = f"{level:.0f}"
    r = s["recordings"]
    out |= {"units": f"{r['test_units']:,}", "aishell_units": f"{r['aishell_units']:,}", "aishell_readers": str(r["aishell_readers"]),
            "marks.passed": str(sum(m["passed"] for m in s["marks"].values())), "marks.all": str(len(s["marks"])),
            "marks.missed": ", ".join(k for k, m in s["marks"].items() if not m["passed"]) or "none",
            "scoring.hours": f"{sum(s['scoring_minutes'].values()) / 60:.1f}"}
    a, dev = s["marks"]["A"], s["choices"]
    out["goal"] = "The goal set before was 15%" + (", so it was reached." if a["passed"] else ", so it was missed.")
    missed = [k for k, m in s["marks"].items() if not m["passed"]]
    out["marks.sentence"] = f"{len(s['marks']) - len(missed)} of {len(s['marks'])} marks were passed" + (f"; missed: {', '.join(missed)}." if missed else ".")
    out |= {"dev.one_pass": pct(dev["rate"]["strong_noise"][str(dev["rate"]["chosen"])]), "dev.start": pct(s["start"]["strong"]),
            "dev.eight": pct(dev["run"]["rates"]["noisy"]["strong"]), "dev.sixteen": pct(dev["run"]["rates"]["noisy-long"]["strong"]),
            "start.same": str(s["start"]["same"]), "start.all": str(s["start"]["recordings"]), "download.gb": f"{s['download_gb']:.1f}"}
    for name, minutes in s["training_minutes"].items():
        out[f"minutes.{name}"] = f"{minutes:.0f}"
    t = s["training_speech"]
    out |= {"train.fleurs": f"{t['fleurs']:,}", "train.aishell": f"{t['aishell']:,}", "train.sentences": f"{t['fleurs_sentences']:,}", "train.hours": f"{t['hours']:.0f}"}
    out |= {"browser": f"{s['browser_s_per_s']:.2f}", "filter.cost": f"{s['speed']['filter-' + s['filter']['chosen'].rsplit('-', 1)[0]]['median'] / s['speed']['trained-int8']['median']:.0f}",
            "filter.fewer": pct(1 - s["error_rates"][s["filter"]["name"]]["strong"]["cer"] / s["error_rates"]["published-int8"]["strong"]["cer"], 0)}
    n = s["next_step"]
    out |= {"next.sentences": f"{n['sentences']:,}", "next.used": f"{n['used']:,}",
            "next.t4": f"{n['hours'] * 3600 / n['t4_sound_per_second'] / 60:.0f}", "next.laptop": f"{n['hours'] * 3600 / n['laptop_sound_per_second'] / 60:.0f}"}
    step = dev["files"]["step_chosen"]
    cost = points(dev["files"]["strong_noise_320_minus_640"])
    out["choice.step"] = (f"Steps of 320 ms show text earlier and cost {cost} points in strong noise. The limit was 1.0, so the setting for a device is {step} ms.")
    gain, best = 100 * s["filter"]["gain_on_tuning"], s["filter"]["chosen"].rsplit("-", 1)
    out["choice.filter"] = (f"Of two noise filters in front of the model, {FILTERS[best[0]]} was best there, with {best[1]}% filtered and the rest original sound: {abs(gain):.1f} points "
                            f"{'fewer' if gain > 0 else 'more'} errors in strong noise.")
    return {f"v2.{k}": v for k, v in out.items()}


def fill(text: str, s: dict) -> str:
    text = re.sub(r"<!-- (v2-[a-z]+) -->.*?<!-- /\1 -->", lambda m: f"<!-- {m[1]} -->\n{markdown(TABLES[m[1]](s))}\n<!-- /{m[1]} -->", text, flags=re.S)
    values = figures(s)
    return re.sub(r"<!-- =(v2\.[\w.+-]+) -->.*?<!-- / -->", lambda m: f"<!-- ={m[1]} -->{values[m[1]]}<!-- / -->", text, flags=re.S)
