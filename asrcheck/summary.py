"""Turn the saved outputs into every number used in the README and on the page.

    python -m asrcheck.summary           # writes results/summary.json, results/ten_pairs.md, the figures of
                                         # docs/first_version.md and those of the first version in the README
    python -m asrcheck.summary --check   # fails if the committed files differ from a fresh calculation

No speech model is needed: the outputs in results/outputs are scored again from the text.
"""
import json
import re
import sys

import numpy as np

from asrcheck import gate
from asrcheck.engines import ALL, MODELS, PLANNED_WHISPER, WHISPER_FILE
from asrcheck.mixing import CONDITIONS, LEVELS
from asrcheck.recognise import rows_of
from asrcheck.sampling import CLIPS, ROOT
from asrcheck.scoring import align, cer, count, interval, paired_difference, resamples
from asrcheck.textnorm import han_only, normalise

ROUNDS, SEED = 5000, 20261227
MAIN = "zipformer-int8"
RESULTS = ROOT / "results"
SOUND = RESULTS / "sound.json"
CUT, CUT_CONDITIONS = "conformer-int8-silence-cut", ("quiet", "metro_strong")
RERUN = RESULTS / "rerun.json"
EARLY = 0.2  # seconds; text this much before the found start of the voice cannot come from the voice
FAMILIES = ("zipformer", "conformer")


def load() -> tuple[list[dict], dict]:
    clips = [c for c in json.loads(CLIPS.read_text(encoding="utf-8")) if c["split"] != "pilot"]
    outputs = {}
    for model in ALL:
        table = {(r["condition"], r["clip"]): r for r in rows_of(model)}
        missing = [(cond, c["clip"]) for cond in CONDITIONS for c in clips if (cond, c["clip"]) not in table
                   and (c["split"] == "test" or model != PLANNED_WHISPER)]
        assert not missing, f"{model}: {len(missing)} recordings not run yet, for example {missing[0]}"
        outputs[model] = table
    return clips, outputs


def score_all(clips: list[dict], outputs: dict) -> dict:
    """Counts as arrays: scores[model][condition][key] has one entry per clip, in the order of clips."""
    refs = [normalise(c["reference"]) for c in clips]
    scores = {}
    for model, table in outputs.items():
        scores[model] = {}
        for condition in CONDITIONS:
            rows = [table[condition, c["clip"]] for c in clips]
            hyps = [normalise(r["text"]) for r in rows]
            counts = [count(ref, hyp) for ref, hyp in zip(refs, hyps)]
            han = [count(han_only(ref), han_only(hyp)) for ref, hyp in zip(refs, hyps)]
            cell = {key: np.array([c[key] for c in counts]) for key in ("sub", "del", "ins", "errors", "units")}
            cell["han_errors"] = np.array([c["errors"] for c in han])
            cell["han_units"] = np.array([c["units"] for c in han])
            cell["confidence"] = np.array([r["confidence"] for r in rows])
            scores[model][condition] = cell
    return scores


def error_rates(scores: dict, clips: list[dict], draws: np.ndarray) -> dict:
    plain = np.array([not re.search(r"[0-9A-Za-z¼-¾]", c["reference"]) for c in clips])
    table = {}
    for model, conditions in scores.items():
        for name, s in conditions.items():
            low, high = interval(s["errors"], s["units"], draws)
            table.setdefault(model, {})[name] = {
                "cer": cer(s["errors"], s["units"]), "low": low, "high": high,
                "errors": int(s["errors"].sum()), "units": int(s["units"].sum()),
                "more_wrong_than_right": int((s["errors"] > s["units"]).sum()),
                "wrong": int(s["sub"].sum()), "missing": int(s["del"].sum()), "extra": int(s["ins"].sum()),
                "cer_without_digits_or_latin": cer(s["errors"][plain], s["units"][plain]),
                "cer_chinese_only": cer(s["han_errors"], s["han_units"])}
    return table


def order(table: dict, key: str) -> dict:
    return {c: sorted(table, key=lambda m: table[m][c][key]) for c in CONDITIONS}


def extra_outside(ref: list[str], hyp: list[str]) -> int:
    """Extra characters before the first or after the last correct one: words heard where nobody read."""
    kinds = [kind for kind, _, _ in align(ref, hyp)]
    if "ok" not in kinds:
        return kinds.count("ins")
    first, last = kinds.index("ok"), len(kinds) - 1 - kinds[::-1].index("ok")
    return kinds[:first].count("ins") + kinds[last + 1:].count("ins")


def extra_words(clips: list[dict], outputs: dict) -> dict:
    """Added after scoring, to explain the many extra characters in the metro noise."""
    refs = {c["clip"]: normalise(c["reference"]) for c in clips}
    out = {}
    for model in MODELS:
        for condition in CONDITIONS:
            extra = [extra_outside(ref, normalise(outputs[model][condition, clip]["text"])) for clip, ref in refs.items()]
            out.setdefault(model, {})[condition] = {
                "characters": sum(extra), "recordings": sum(e > 0 for e in extra), "most_in_one": max(extra)}
    return out


def silence_cut(clips: list[dict], outputs: dict, draws: np.ndarray) -> dict:
    """The compressed Conformer with the silence around the voice cut away (scripts/silence_cut.py)."""
    texts = {(r["condition"], r["clip"]): r["text"] for r in rows_of(CUT)}
    refs = {c["clip"]: normalise(c["reference"]) for c in clips}
    units, out = [len(ref) for ref in refs.values()], {}
    for condition in CUT_CONDITIONS:
        cut = {clip: normalise(texts[condition, clip]) for clip in refs}
        whole = {clip: normalise(outputs["conformer-int8"][condition, clip]["text"]) for clip in refs}
        errors = {name: np.array([count(ref, hyps[clip])["errors"] for clip, ref in refs.items()])
                  for name, hyps in (("cut", cut), ("whole", whole))}
        gap, low, high = paired_difference(errors["cut"], errors["whole"], units, draws)
        out[condition] = {"cer_whole": cer(errors["whole"], units), "cer_cut": cer(errors["cut"], units),
                          "added": gap, "low": low, "high": high,
                          "extra_whole": sum(extra_outside(ref, whole[clip]) for clip, ref in refs.items()),
                          "extra_cut": sum(extra_outside(ref, cut[clip]) for clip, ref in refs.items())}
    return out


def gaps(scores: dict, draws: np.ndarray) -> dict:
    """The three compressed models against each other, on the same recordings."""
    out = {}
    for name, first, second in (("streaming_minus_conformer", MAIN, "conformer-int8"),
                                ("whisper_minus_streaming", "whisper-small-int8", MAIN)):
        out[name] = {}
        for c in CONDITIONS:
            gap, low, high = paired_difference(scores[first][c]["errors"], scores[second][c]["errors"],
                                               scores[first][c]["units"], draws)
            out[name][c] = {"points": gap, "low": low, "high": high}
    return out


def compression(scores: dict, sizes: dict, draws: np.ndarray) -> dict:
    out = {}
    for family in FAMILIES:
        full, small = scores[f"{family}-fp32"], scores[f"{family}-int8"]
        rows = {}
        for name in CONDITIONS:
            gap, low, high = paired_difference(small[name]["errors"], full[name]["errors"], small[name]["units"], draws)
            rows[name] = {"added": gap, "low": low, "high": high}
        total = {k: sum(s[c]["errors"] for c in CONDITIONS) for k, s in (("full", full), ("small", small))}
        units = sum(full[c]["units"] for c in CONDITIONS)
        gap, low, high = paired_difference(total["small"], total["full"], units, draws)
        rows["all five"] = {"added": gap, "low": low, "high": high,
                            "cer_original": cer(total["full"], units), "cer_compressed": cer(total["small"], units)}
        out[family] = {"original_mb": sizes[f"{family}-fp32"], "compressed_mb": sizes[f"{family}-int8"],
                       "smaller_by": 1 - sizes[f"{family}-int8"] / sizes[f"{family}-fp32"], "conditions": rows}
    return out


def flat(scores: dict, model: str, sound: dict, clips: list[dict]) -> dict:
    """One row per recording: whether it was badly recognised, how sure the model was, how loud the voice was."""
    names = list(CONDITIONS)
    rate = np.concatenate([scores[model][c]["errors"] / scores[model][c]["units"] for c in names])
    return {"rate": rate, "confidence": np.concatenate([scores[model][c]["confidence"] for c in names]),
            "loudness": np.array([sound["voice_above_background_db"][c][k["clip"]] for c in names for k in clips]),
            "groups": np.tile(np.arange(len(clips)), len(names)), "condition": np.repeat(names, len(clips))}


def repeat_rule(test: dict, threshold: dict, draws: np.ndarray, limit: float = gate.BAD) -> dict:
    bad, bad_t = test["rate"] > limit, threshold["rate"] > limit
    out = {"bad_means_cer_over": limit, "threshold_recordings": len(bad_t), "threshold_bad": int(bad_t.sum())}
    stops = {}
    for name in ("confidence", "loudness"):
        cut = gate.choose_threshold(threshold[name], bad_t)
        stops[name] = test[name] < cut
        on_threshold = gate.outcome(threshold[name] < cut, bad_t)
        out[name] = {"threshold": cut, "stop_share_on_threshold_set": on_threshold["stopped"] / len(bad_t),
                     **gate.outcome(stops[name], bad), "ranking": gate.ranking(test[name], bad),
                     "caught_interval": gate.share_interval(stops[name], bad, test["groups"], draws),
                     "false_stop_interval": gate.share_interval(stops[name], ~bad, test["groups"], draws),
                     "right_interval": gate.share_interval(bad, stops[name], test["groups"], draws)}
    share = out["confidence"]["stopped"] / len(bad)
    out["random_same_share"] = {"stopped": out["confidence"]["stopped"], "caught_share": share,
                                "right_share": float(bad.mean()), "false_stop_share": share,
                                "caught_share_for_loudness_stops": out["loudness"]["stopped"] / len(bad)}
    low, high = gate.share_difference_interval(stops["confidence"], stops["loudness"], bad, test["groups"], draws)
    out["caught_more_than_loudness"] = {
        "difference": out["confidence"]["caught_share"] - out["loudness"]["caught_share"], "low": low, "high": high}
    # The two thresholds stop different numbers of recordings. Here loudness stops as many as confidence does.
    equal = gate.lowest(test["loudness"], out["confidence"]["stopped"])
    low, high = gate.share_difference_interval(stops["confidence"], equal, bad, test["groups"], draws)
    out["loudness_same_number_of_stops"] = {
        **gate.outcome(equal, bad), "confidence_caught_more": out["confidence"]["caught_share"] - float(equal[bad].mean()),
        "low": low, "high": high}
    before, after = float(test["rate"].mean()), float(test["rate"][~stops["confidence"]].mean())
    out["mean_clip_cer"] = {"all": before, "let_through": after}
    out["by_condition"] = {c: gate.outcome(stops["confidence"][test["condition"] == c], bad[test["condition"] == c])
                           for c in CONDITIONS}
    return out


def first_text(clips: list[dict], outputs: dict, sound: dict, speed: dict) -> dict:
    """Seconds from the start of the voice to the first character, on the speaker's clock."""
    names = [c["clip"] for c in clips]
    start = np.array([sound["voice_start_s"][n] for n in names])
    end = np.array([sound["voice_end_s"][n] for n in names])
    out = {"sentence_s": spread(end - start)}
    for model in MODELS:
        passes = speed[model]["passes"]
        if model.startswith("zipformer"):
            rows = [outputs[model]["quiet", n] for n in names]
            written = np.array([r["first_heard_s"] is not None for r in rows])
            first = np.array([r["first_heard_s"] or np.nan for r in rows]) - start
            last = np.array([r["last_heard_s"] for r in rows]) - end
            computing = float(np.median([p["first_text_compute_s"] for p in passes]))
            out[model] = {"clips_with_text": int(written.sum()), "waiting_for_sound_s": spread(first[written]),
                          "computing_s": computing, "first_character_s": float(np.median(first[written])) + computing,
                          "text_complete_after_end_s": float(np.median(last)) + float(
                              np.median([p["last_text_compute_s"] for p in passes]))}
        else:
            computing = float(np.median(np.median([p["compute_s"] for p in passes], axis=0)))
            out[model] = {"waiting_for_sound_s": spread(end - start), "computing_s": computing,
                          "first_character_s": float(np.median(end - start)) + computing,
                          "text_complete_after_end_s": computing}
    return out


def waiting_in_noise(clips: list[dict], outputs: dict, sound: dict) -> dict:
    """How long the main model waits for sound in each condition; below zero it wrote before the voice started."""
    start = np.array([sound["voice_start_s"][c["clip"]] for c in clips])
    out = {}
    for condition in CONDITIONS:
        first = [outputs[MAIN][condition, c["clip"]]["first_heard_s"] for c in clips]
        assert None not in first, f"{condition}: a recording without any text needs a rule of its own"
        out[condition] = {**spread(np.array(first) - start), "written_before_the_voice": int((np.array(first) < start - EARLY).sum())}
    return out


def spread(values: np.ndarray) -> dict:
    low, middle, high = np.percentile(values, [10, 50, 90])
    return {"median": float(middle), "p10": float(low), "p90": float(high)}


def rounded(value, digits: int = 4):
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    return round(value, digits) if isinstance(value, float) else value


def build() -> dict:
    clips, outputs = load()
    sound = json.loads(SOUND.read_text(encoding="utf-8"))
    speed = {m: json.loads((RESULTS / "speed" / f"{m}.json").read_text(encoding="utf-8")) for m in MODELS}
    test = [c for c in clips if c["split"] == "test"]
    held = [c for c in clips if c["split"] == "threshold"]
    scores = score_all(test, outputs)
    scores_t = score_all(held, {m: outputs[m] for m in MODELS})
    draws = resamples(len(test), ROUNDS, SEED)
    planned = {PLANNED_WHISPER: scores.pop(PLANNED_WHISPER)}
    table = error_rates(scores, test, draws)
    sizes = {m: sound["model_bytes"][m] / 1e6 for m in MODELS}
    rules = {m: repeat_rule(flat(scores, m, sound, test), flat(scores_t, m, sound, held), draws) for m in MODELS}
    main_test, main_held = flat(scores, MAIN, sound, test), flat(scores_t, MAIN, sound, held)
    pauses = np.array([sound["pauses_lower_level_by_db"][c["clip"]] for c in test])
    stuck = planned[PLANNED_WHISPER]["quiet"]
    fetched = json.loads((ROOT / "scripts" / "downloads.json").read_text(encoding="utf-8"))
    return rounded({
        "recordings": {"test": len(test), "test_s": sum(c["seconds"] for c in test), "threshold": len(held), **sound["test_sentences"],
                       "test_units": table[MAIN]["quiet"]["units"],
                       "with_digits_or_latin": sum(bool(re.search(r"[0-9A-Za-z¼-¾]", c["reference"])) for c in test)},
        "noise": {c: {"snr_db": LEVELS[c.split("_")[1]],
                      "voice_band_snr_db": sound["voice_band_snr_db"][c]} for c in CONDITIONS if c != "quiet"},
        "pauses_lower_level_by_db": {"median": float(np.median(pauses)), "most": float(pauses.max())},
        "download_gb": (sum(f["bytes"] for f in fetched) + sound["model_files"]["whisper-small-int8"][WHISPER_FILE]) / 1e9,
        "error_rates": table,
        "order": order(table, "cer"), "order_without_digits_or_latin": order(table, "cer_without_digits_or_latin"),
        "gaps": gaps(scores, draws),
        "compression": compression(scores, sizes, draws), "model_mb": sizes,
        "encoder_tables_mb": {f: {k: v / 1e6 for k, v in kinds.items()} for f, kinds in sound["encoder_tables_bytes"].items()},
        "extra_outside_the_sentence": extra_words(test, outputs), "silence_cut": silence_cut(test, outputs, draws),
        "whisper_as_planned": error_rates(planned, test, draws)[PLANNED_WHISPER],
        "worst_planned_recording_points": float(stuck["errors"].max() / stuck["units"].sum()), "repeat_rule": rules,
        "repeat_rule_other_limits": {str(x): repeat_rule(main_test, main_held, draws, x) for x in (0.2, 0.5)},
        "first_text": first_text(test, outputs, sound, speed), "waiting_for_sound": waiting_in_noise(test, outputs, sound),
        "speed": {m: {"passes": [p["time_per_audio_second"] for p in s["passes"]],
                      "median": float(np.median([p["time_per_audio_second"] for p in s["passes"]])),
                      "load_by_others_pct": [p["load_by_others_pct"] for p in s["passes"]],
                      "memory_added_mb": s["memory_added_mb"], "provisional": s["provisional"]} for m, s in speed.items()},
        "scoring_run_minutes": {m: sum(r["compute_s"] for r in outputs[m].values()) / 60 for m in ALL},
        "rerun": json.loads(RERUN.read_text(encoding="utf-8")),
    })


def ten_pairs(clips: list[dict], outputs: dict) -> str:
    """Ten references and outputs after the text rules, drawn by the seed: the reader can judge the rules."""
    test = [c for c in clips if c["split"] == "test"]
    numbers = [c for c in test if re.search(r"\d", c["reference"])]
    rng = np.random.default_rng(SEED)
    chosen = [numbers[i] for i in rng.choice(len(numbers), 5, replace=False)]
    others = [c for c in test if c not in chosen]
    chosen += [others[i] for i in rng.choice(len(others), 5, replace=False)]
    models = ("zipformer-int8", "conformer-int8", "whisper-small-int8")
    lines = ["# Ten sentences before and after the text rules", "",
             "Five sentences with digits and five others, drawn by the fixed seed. Condition: street noise, mild.",
             "Spaces separate the units that are compared.", ""]
    for number, clip in enumerate(chosen, 1):
        ref = normalise(clip["reference"])
        lines += [f"## {number}. {clip['clip']}", "", f"- Reference as written: {clip['reference']}",
                  f"- Reference as compared: {' '.join(ref)}"]
        for model in models:
            text = outputs[model]["street_mild", clip["clip"]]["text"]
            hyp = normalise(text)
            c = count(ref, hyp)
            lines += [f"- {model} wrote: {text}", f"  - as compared: {' '.join(hyp)}",
                      f"  - {c['errors']} errors in {c['units']} units"]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    from asrcheck.report import fill

    fresh = json.loads(json.dumps(build()))
    clips, outputs = load()
    pages = [ROOT / "docs" / "first_version.md", ROOT / "README.md"]
    files = {RESULTS / "summary.json": json.dumps(fresh, indent=1) + "\n", RESULTS / "ten_pairs.md": ten_pairs(clips, outputs),
             **{page: fill(page.read_text(encoding="utf-8"), fresh) for page in pages}}
    for path, text in files.items():
        if "--check" in sys.argv:
            assert path.read_text(encoding="utf-8") == text, f"{path.name} does not match a fresh calculation"
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
    print("matches" if "--check" in sys.argv else "written", ", ".join(p.name for p in files))


if __name__ == "__main__":
    main()
