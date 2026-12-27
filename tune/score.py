"""Every number of the second version, from the saved outputs. No speech model is needed.

    python -m tune.score            # writes results/v2/summary.json, docs/trained.svg and the README's figures
    python -m tune.score --check    # fails if the committed files differ from a fresh calculation
"""
import json
import sys

import numpy as np

from asrcheck.sampling import ROOT
from asrcheck.scoring import cer, count, interval, paired_difference, resamples
from asrcheck.summary import rounded
from asrcheck.textnorm import normalise
from tune.paths import LISTS, RESULTS, read_json

ROUNDS, SEED = 5000, 20261231
DIGITS = 6  # kept in summary.json. The README prints 1 or 2 of a percentage; with 4 kept, 9.646% was rounded twice, to 9.7%
CONDITIONS = ("quiet", "street_mild", "street_strong", "metro_mild", "metro_strong", "wind_mild", "wind_strong")
STRONG = ("street_strong", "metro_strong", "wind_strong")
SYSTEMS = ("trained-int8", "noisy-8-int8", "noisy-16-int8", "control-int8", "published-int8", "publisher-int8", "trained-fp32", "trained-4bit",
           "trained-int8-320", "published-int8-320", "zipformer-int8", "conformer-int8", "xasr-480-int8")
BASE, MAIN = "published-int8", "trained-int8"
SHORT = "noisy-8-int8"  # the noisy run that differs from the control in nothing but the noise
# Marks of the design, section 18. Points are shares of all characters.
LIMITS = {"A": 0.15, "C": 0.005, "D": 0.010, "E": (0.005, 27.0), "F": (0.010, 19.0), "G": (0.010, 0.005), "H": 0.010}


def outputs_of(system: str):
    """The chosen run and the run it was chosen from are one file, so its texts are stored once."""
    if system == MAIN:
        system = {"noisy": SHORT, "noisy-long": "noisy-16-int8"}[read_json(RESULTS / "choices.json")["run"]["chosen"]]
    return RESULTS / "outputs" / f"{system}.jsonl"


def rows_of(system: str) -> dict:
    lines = outputs_of(system).read_text(encoding="utf-8").splitlines()
    return {(r["condition"], r["clip"]): r for r in map(json.loads, lines)}


def lists() -> tuple[list[dict], list[dict]]:
    return read_json(LISTS / "test.json"), read_json(LISTS / "aishell_test.json")


def errors_of(system: str) -> dict[str, np.ndarray]:
    """Wrong characters of every recording, by condition, in the order of the lists."""
    table, (test, aishell) = rows_of(system), lists()
    out = {}
    for condition, clips in [(c, test) for c in CONDITIONS] + [("aishell", aishell)]:
        missing = [c["clip"] for c in clips if (condition, c["clip"]) not in table]
        assert not missing, f"{system}, {condition}: {len(missing)} recordings are missing"
        counts = [count(normalise(c["reference"]), normalise(table[condition, c["clip"]]["text"])) for c in clips]
        out[condition] = np.array([c["errors"] for c in counts])
    return out


class Scores:
    """Error rates and paired differences. Every comparison uses the same draws of sentences."""

    def __init__(self, errors: dict[str, dict[str, np.ndarray]], units: np.ndarray, aishell_units: np.ndarray, rounds: int = ROUNDS):
        self.errors, self.units, self.aishell_units = errors, units, aishell_units
        self.draws = resamples(len(units), rounds, SEED)
        self.aishell_draws = resamples(len(aishell_units), rounds, SEED + 1)

    def mean_rate(self, system: str, conditions) -> np.ndarray:
        """Wrong characters of a recording, averaged over conditions. The recordings are the same, so rates average too."""
        return np.mean([self.errors[system][c] for c in conditions], axis=0)

    def rate(self, system: str, what) -> dict:
        if what == "aishell":
            e, u, d = self.errors[system]["aishell"], self.aishell_units, self.aishell_draws
        else:
            e, u, d = self.mean_rate(system, [what] if isinstance(what, str) else what), self.units, self.draws
        low, high = interval(e, u, d)
        return {"cer": cer(e, u), "low": low, "high": high}

    def gap(self, first: str, second: str, what) -> dict:
        """Error rate of the first minus the second. Below zero the first makes fewer errors."""
        if what == "aishell":
            a, b, u, d = self.errors[first]["aishell"], self.errors[second]["aishell"], self.aishell_units, self.aishell_draws
        else:
            names = [what] if isinstance(what, str) else what
            a, b, u, d = self.mean_rate(first, names), self.mean_rate(second, names), self.units, self.draws
        gap, low, high = paired_difference(a, b, u, d)
        return {"points": gap, "low": low, "high": high}

    def fewer(self, first: str, second: str, conditions) -> dict:
        """By what share the first makes fewer errors than the second."""
        a, b = self.mean_rate(first, conditions), self.mean_rate(second, conditions)
        drawn = 1 - a[self.draws].sum(axis=1) / b[self.draws].sum(axis=1)
        low, high = np.percentile(drawn, [2.5, 97.5])
        return {"share": float(1 - a.sum() / b.sum()), "low": float(low), "high": float(high)}


def marks(s: Scores, megabytes: dict[str, float], mixed: str) -> dict:
    """Judge every mark by the rule that was written down before."""
    fewer, noise = s.fewer(MAIN, BASE, STRONG), s.gap(SHORT, "control-int8", STRONG)
    out = {"A": {**fewer, **{f"gap_{k}": v for k, v in s.gap(MAIN, BASE, STRONG).items()},
                 "passed": fewer["share"] >= LIMITS["A"] and s.gap(MAIN, BASE, STRONG)["high"] < 0},
           "B": {**noise, "passed": noise["high"] < 0}}
    for mark, what in (("C", "quiet"), ("D", "aishell")):
        gap = s.gap(MAIN, BASE, what)
        out[mark] = {**gap, "passed": gap["points"] <= LIMITS[mark]}
    for mark, small in (("E", MAIN), ("F", "trained-4bit")):
        gap, size = s.gap(small, "trained-fp32", CONDITIONS), megabytes[small]
        errors_ok, size_ok = gap["points"] <= LIMITS[mark][0], size <= LIMITS[mark][1]
        out[mark] = {**gap, "megabytes": size, "errors_passed": errors_ok, "size_passed": size_ok, "passed": errors_ok and size_ok}
    gain, quiet = s.gap(mixed, MAIN, STRONG), s.gap(mixed, MAIN, "quiet")
    out["G"] = {**gain, "quiet_points": quiet["points"], "quiet_low": quiet["low"], "quiet_high": quiet["high"],
                "passed": gain["points"] <= -LIMITS["G"][0] and quiet["points"] <= LIMITS["G"][1]}
    gap = s.gap(MAIN, "zipformer-int8", STRONG)
    out["H"] = {**gap, "passed": gap["points"] <= LIMITS["H"]}
    return out


def build() -> dict:
    test, aishell = lists()
    choice = read_json(RESULTS / "filter_choice.json")
    mixed = f"{MAIN}+{choice['best']}"
    names = [n for n in (*SYSTEMS, mixed) if outputs_of(n).exists()]
    units = np.array([len(normalise(c["reference"])) for c in test])
    aishell_units = np.array([len(normalise(c["reference"])) for c in aishell])
    s = Scores({n: errors_of(n) for n in names}, units, aishell_units)
    sizes = read_json(RESULTS / "sizes.json")
    megabytes = {n: v / 1e6 for n, v in sizes["bytes"].items()}
    table = {n: {**{c: s.rate(n, c) for c in (*CONDITIONS, "aishell")}, "strong": s.rate(n, STRONG), "seven": s.rate(n, CONDITIONS)} for n in names}
    pairs = {"trained_minus_published": (MAIN, BASE), "noisy_minus_control": (SHORT, "control-int8"), "control_minus_published": ("control-int8", BASE),
             "repaired_minus_publisher": (BASE, "publisher-int8"), "trained_minus_zipformer": (MAIN, "zipformer-int8"),
             "trained_minus_conformer": (MAIN, "conformer-int8"), "trained_minus_xasr": (MAIN, "xasr-480-int8"),
             "trained320_minus_published320": ("trained-int8-320", "published-int8-320"), "trained320_minus_trained640": ("trained-int8-320", MAIN),
             "filter_minus_none": (mixed, MAIN)}
    if "noisy-16-int8" in names:
        pairs["long_minus_short"] = ("noisy-16-int8", SHORT)
    gaps = {k: {**{c: s.gap(a, b, c) for c in (*CONDITIONS, "aishell")}, "strong": s.gap(a, b, STRONG)} for k, (a, b) in pairs.items()}
    mixing = read_json(LISTS / "mixing_test.json")
    band = {c: float(np.median([r["voice_band_snr_db"] for r in mixing if r["condition"] == c])) for c in CONDITIONS[1:]}
    return rounded({
        "recordings": {"test": len(test), "test_s": sum(c["seconds"] for c in test), "test_units": int(units.sum()),
                       "aishell": len(aishell), "aishell_units": int(aishell_units.sum()), "aishell_readers": len({c["speaker"] for c in aishell})},
        "voice_band_snr_db": band, "error_rates": table, "gaps": gaps,
        "fewer": {"trained_than_published": s.fewer(MAIN, BASE, STRONG), "noisy_than_control": s.fewer(SHORT, "control-int8", STRONG),
                  "trained_than_published_320": s.fewer("trained-int8-320", "published-int8-320", STRONG)},
        "marks": marks(s, megabytes, mixed), "megabytes": megabytes, "filter": {"name": mixed, "chosen": choice["best"], "gain_on_tuning": choice["gain_in_strong_noise"]},
        "diagnosis": read_json(RESULTS / "diagnosis.json"),
        "speed": {p.stem: {"median": float(np.median([r["time_per_audio_second"] for r in m["passes"]])), **{k: m[k] for k in ("provisional", "memory_added_mb")},
                           **({"first_character_s": m["first_character_s"]} if "first_character_s" in m else {})}
                  for p in sorted((RESULTS / "speed").glob("*.json")) for m in [read_json(p)]},
        "next_step": {**read_json(RESULTS / "next_step.json"),
                      **{f"{who}_sound_per_second": json.loads((RESULTS / "training" / f"{run}.jsonl").read_text(encoding="utf-8").splitlines()[-1])["sound_per_second"]
                         for who, run in (("t4", "noisy-long"), ("laptop", "noisy"))}},
        "browser_s_per_s": sum(read_json(RESULTS / "browser.json")["computing_s"]) / sum(read_json(RESULTS / "browser.json")["sound_s"]),
        "training_speech": {"fleurs": len(read_json(LISTS / "train_fleurs.json")), "aishell": len(read_json(LISTS / "train_aishell.json")),
                            "fleurs_sentences": len({r["text"] for r in read_json(LISTS / "train_fleurs.json")}),
                            "hours": sum(r["seconds"] for n in ("fleurs", "aishell") for r in read_json(LISTS / f"train_{n}.json")) / 3600},
        "training_minutes": {n: json.loads((RESULTS / "training" / f"{n}.jsonl").read_text(encoding="utf-8").splitlines()[-1])["minutes"]
                             for n in ("clean", "noisy", "noisy-long")},
        "start": {"strong": read_json(RESULTS / "start_choice.json")["rates"]["2026, 32-bit"]["strong"],
                  "same": read_json(RESULTS / "start_check.json")["torch_equals_onnx"], "recordings": read_json(RESULTS / "start_check.json")["recordings"]},
        "download_gb": sum(r["bytes"] for r in read_json(ROOT / "scripts" / "downloads_v2.json") + read_json(RESULTS / "parts.json")) / 1e9,
        "scoring_minutes": {n: sum(r["compute_s"] for r in rows_of(n).values()) / 60 for n in names if n != MAIN},
        "choices": read_json(RESULTS / "choices.json"),
    }, DIGITS)


def main() -> None:
    from tune.chart import readme_svg
    from tune.report import fill

    fresh = json.loads(json.dumps(build()))
    readme = ROOT / "README.md"
    files = {RESULTS / "summary.json": json.dumps(fresh, indent=1) + "\n", ROOT / "docs" / "trained.svg": readme_svg(fresh["error_rates"]),
             readme: fill(readme.read_text(encoding="utf-8"), fresh)}
    for path, text in files.items():
        if "--check" in sys.argv:
            assert path.read_text(encoding="utf-8") == text, f"{path.name} does not match a fresh calculation"
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
    print("matches" if "--check" in sys.argv else "written", ", ".join(p.name for p in files))


if __name__ == "__main__":
    main()
