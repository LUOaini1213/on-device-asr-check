"""Write the numbers into the README and the page, so that no figure is typed by hand.

Text between <!-- name --> and <!-- /name --> is replaced by the block of that name below.
Single figures in running text use <!-- =name -->...<!-- / --> and come from `figures`.
"""
import re

NAMES = {"zipformer-fp32": "Streaming Zipformer, original", "zipformer-int8": "Streaming Zipformer, compressed",
         "conformer-fp32": "Conformer, original", "conformer-int8": "Conformer, compressed",
         "whisper-small-int8": "Whisper small, compressed"}
SHORT = {"zipformer": "Streaming Zipformer", "conformer": "Conformer"}
CONDITIONS = {"quiet": "No noise added", "street_mild": "Street, mild", "street_strong": "Street, strong",
              "metro_mild": "Metro, mild", "metro_strong": "Metro, strong"}
MAIN = "zipformer-int8"


def pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def points(value: float) -> str:
    text = f"{100 * value:+.1f}"
    return "0.0" if float(text) == 0 else text


def span(low: float, high: float, digits: int = 1) -> str:
    return f"{100 * low:.{digits}f} to {100 * high:.{digits}f}"


def error_table(s: dict) -> list[list[str]]:
    rows = [["Wrong characters (95% interval)", *CONDITIONS.values()]]
    for model, name in NAMES.items():
        cells = s["error_rates"][model]
        rows.append([name, *(f"{pct(cells[c]['cer'])} ({span(cells[c]['low'], cells[c]['high'])})" for c in CONDITIONS)])
    cells = s["whisper_as_planned"]
    rows.append(["Whisper small as first planned, without second tries",
                 *(f"{pct(cells[c]['cer'])} ({span(cells[c]['low'], cells[c]['high'])})" for c in CONDITIONS)])
    return rows


def compression_table(s: dict) -> list[list[str]]:
    rows = [["Compressed minus original", "File size", "Errors, all five conditions", *CONDITIONS.values()]]
    for family, name in SHORT.items():
        c = s["compression"][family]
        total = c["conditions"]["all five"]
        rows.append([name, f"{c['original_mb']:.0f} to {c['compressed_mb']:.0f} MB",
                     f"{pct(total['cer_original'])} to {pct(total['cer_compressed'])}: {points(total['added'])} points "
                     f"({span(total['low'], total['high'])})",
                     *(f"{points(c['conditions'][k]['added'])} ({span(c['conditions'][k]['low'], c['conditions'][k]['high'])})"
                       for k in CONDITIONS)])
    return rows


def speed_table(s: dict) -> list[list[str]]:
    rows = [["Model", "Files", "Added memory", "Time for one second of audio (three passes)", "Processor used by other programs",
             "First character after the voice starts", "Text complete after the voice ends"]]
    for model, name in NAMES.items():
        v, f = s["speed"][model], s["first_text"][model]
        mark = " *" if v["provisional"] else ""
        rows.append([name, f"{s['model_mb'][model]:.0f} MB", f"{v['memory_added_mb']} MB",
                     f"{v['median']:.2f} s ({', '.join(f'{p:.2f}' for p in v['passes'])}){mark}",
                     "{:.0f} to {:.0f}%".format(min(v["load_by_others_pct"]), max(v["load_by_others_pct"])),
                     f"{f['first_character_s']:.1f} s{mark}", f"{f['text_complete_after_end_s']:.1f} s{mark}"])
    return rows


def rule_table(s: dict) -> list[list[str]]:
    rows = [["Model", "Badly recognised, of 500", "Stopped", "of these really bad", "Good ones stopped by mistake",
             "Bad ones caught (95% interval)", "Caught by loudness alone", "Caught by chance"]]
    for model, name in NAMES.items():
        r = s["repeat_rule"][model]
        c, loud = r["confidence"], r["loudness"]
        rows.append([name, str(c["bad"]), str(c["stopped"]), f"{c['stopped_bad']} ({pct(c['right_share'], 0)})",
                     f"{c['stopped_good']} of {c['recordings'] - c['bad']} ({pct(c['false_stop_share'], 0)})",
                     f"{pct(c['caught_share'], 0)} ({span(*c['caught_interval'], 0)})",
                     f"{pct(loud['caught_share'], 0)}, with {pct(loud['false_stop_share'], 0)} of good ones stopped",
                     pct(r["random_same_share"]["caught_share"], 0)])
    return rows


def rule_by_condition(s: dict) -> list[list[str]]:
    rows = [["Compressed streaming model", "Badly recognised, of 100", "Stopped", "Really bad", "Stopped by mistake"]]
    for key, name in CONDITIONS.items():
        o = s["repeat_rule"][MAIN]["by_condition"][key]
        rows.append([name, str(o["bad"]), str(o["stopped"]), str(o["stopped_bad"]), str(o["stopped_good"])])
    return rows


TABLES = {"errors": error_table, "compression": compression_table, "speed": speed_table, "rule": rule_table,
          "rule-by-condition": rule_by_condition}


def markdown(rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([lines[0], "|---" * len(rows[0]) + "|", *lines[1:]])


def html(rows: list[list[str]]) -> str:
    head = "".join(f'<th scope="col">{c}</th>' for c in rows[0])
    body = "".join(f'<tr><th scope="row">{r[0]}</th>' + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>" for r in rows[1:])
    return f'<div class="wide" tabindex="0"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def figures(s: dict) -> dict[str, str]:
    """Every single figure used in running text."""
    e, rule, first = s["error_rates"], s["repeat_rule"][MAIN], s["first_text"]
    comp = s["compression"]
    out = {}
    for model in NAMES:
        for condition in CONDITIONS:
            out[f"{model}.{condition}"] = pct(e[model][condition]["cer"])
        out[f"{model}.first"] = f"{first[model]['first_character_s']:.1f}"
        out[f"{model}.caught"] = pct(s["repeat_rule"][model]["confidence"]["caught_share"], 0)
        out[f"{model}.mb"] = f"{s['model_mb'][model]:.0f}"
        out[f"{model}.done"] = f"{first[model]['text_complete_after_end_s']:.1f}"
    longest = max(first[m]["first_character_s"] for m in NAMES)
    for model in NAMES:
        out[f"{model}.bar"] = f"{100 * first[model]['first_character_s'] / longest:.0f}%"
    for family, c in comp.items():
        total = c["conditions"]["all five"]
        out[f"{family}.smaller"] = pct(c["smaller_by"], 0)
        out[f"{family}.added"] = points(total["added"]).lstrip("+")
        out[f"{family}.added_interval"] = span(total["low"], total["high"])
    c = rule["confidence"]
    out |= {"rule.stopped": str(c["stopped"]), "rule.bad": str(c["bad"]), "rule.stopped_bad": str(c["stopped_bad"]),
            "rule.stopped_good": str(c["stopped_good"]), "rule.good": str(c["recordings"] - c["bad"]),
            "rule.caught": pct(c["caught_share"], 0), "rule.caught_interval": span(*c["caught_interval"], 0),
            "rule.right": pct(c["right_share"], 0), "rule.false": pct(c["false_stop_share"], 0),
            "rule.missed": str(c["bad"] - c["stopped_bad"]), "rule.threshold": f"{c['threshold']:.2f}",
            "rule.threshold_bad": str(rule["threshold_bad"]),
            "rule.loudness_caught": pct(rule["loudness"]["caught_share"], 0),
            "rule.loudness_false": pct(rule["loudness"]["false_stop_share"], 0),
            "rule.rank": pct(c["ranking"], 0), "rule.loudness_rank": pct(rule["loudness"]["ranking"], 0),
            "rule.gap": f"{100 * rule['caught_more_than_loudness']['difference']:.0f}",
            "rule.gap_interval": span(rule["caught_more_than_loudness"]["low"], rule["caught_more_than_loudness"]["high"], 0),
            "rule.chance": pct(rule["random_same_share"]["caught_share"], 0),
            "sentence.median": f"{first['sentence_s']['median']:.1f}",
            "zipformer.wait_range": "{p10:.1f} to {p90:.1f}".format(**first[MAIN]["waiting_for_sound_s"]),
            "speed.load": "{:.0f} to {:.0f}%".format(*(pick(x for v in s["speed"].values() for x in v["load_by_others_pct"])
                                                       for pick in (min, max))),
            "zipformer.wait": f"{first[MAIN]['waiting_for_sound_s']['median']:.1f}",
            "run.minutes": f"{sum(s['scoring_run_minutes'][m] for m in NAMES):.0f}",
            "run.extra": f"{sum(s['scoring_run_minutes'].values()) - sum(s['scoring_run_minutes'][m] for m in NAMES):.0f}",
            "digits": str(s["recordings"]["with_digits_or_latin"]),
            "units": f"{s['recordings']['test_units']:,}"}
    for name, noise in s["noise"].items():
        out[f"band.{name}"] = f"{noise['voice_band_snr_db']:+.0f}"
    for model, extra in s["extra_outside_the_sentence"].items():
        for condition, number in extra.items():
            out[f"extra.{model}.{condition}"] = str(number)
    for name, cells in s["gaps"].items():
        for condition, gap in cells.items():
            out[f"{name}.{condition}"] = f"{100 * gap['points']:.1f} points, {span(gap['low'], gap['high'])}"
    for limit, r in s["repeat_rule_other_limits"].items():
        for key, value in (("bad", r["confidence"]["bad"]), ("caught", pct(r["confidence"]["caught_share"], 0)),
                           ("false", pct(r["confidence"]["false_stop_share"], 0)),
                           ("loudness", pct(r["loudness"]["caught_share"], 0))):
            out[f"limit{limit}.{key}"] = str(value)
    for condition, cell in s["whisper_as_planned"].items():
        out[f"planned.{condition}"] = pct(cell["cer"])
        out[f"planned.{condition}.over"] = str(cell["more_wrong_than_right"])
    return out


def _replace(text: str, s: dict, table) -> str:
    def block(match: re.Match) -> str:
        return f"<!-- {match[1]} -->\n{table(TABLES[match[1]](s))}\n<!-- /{match[1]} -->"

    text = re.sub(r"<!-- ([a-z-]+) -->.*?<!-- /\1 -->", block, text, flags=re.S)
    values = figures(s)
    return re.sub(r"<!-- =([\w.-]+) -->.*?<!-- / -->", lambda m: f"<!-- ={m[1]} -->{values[m[1]]}<!-- / -->", text, flags=re.S)


def fill(readme: str, s: dict) -> str:
    return _replace(readme, s, markdown)


def fill_page(page: str, s: dict) -> str:
    """The page keeps no markers: they are only useful in the template."""
    return re.sub(r"<!-- /?=?[\w.-]* ?-->|<!-- / -->", "", _replace(page, s, html))
