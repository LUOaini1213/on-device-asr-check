"""Break the code on purpose, one place at a time, and check that a test goes red each time.

    python tools/mutation_check.py --jobs 5     # five side by side; writes results/mutation_check.json
"""
import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# file, text to find, text to put in, what goes wrong
CHANGES = [
    ("textnorm.py", '"两": "二", ', "", "200 and 两百 no longer match"),
    ("textnorm.py", r'rf"(?<!\d){year}(?=\s*年)"', r'rf"(?<!\d){year}(?=\s*岁)"', "years are read as quantities"),
    ("textnorm.py", 'if gap and not text.endswith("零"):', "if False:", "105 becomes 一百五"),
    ("textnorm.py", "_converter().convert(text).translate", "text.translate", "traditional characters count as errors"),
    ("textnorm.py", 'ZHE.sub("着", _converter().convert(text).translate(LEFT_OVER))', "_converter().convert(text)",
     "緊接著 counts as a wrong character"),
    ("textnorm.py", 'r"百分之\\1"', 'r"\\1"', "the percent sign is lost"),
    ("scoring.py", "+ (ref[i - 1] != hyp[j - 1]),\n                             cost[i - 1][j] + 1",
     "+ 2 * (ref[i - 1] != hyp[j - 1]),\n                             cost[i - 1][j] + 1", "a wrong character costs two"),
    ("scoring.py", "errors[draws].sum(axis=1) / units[draws].sum(axis=1)", "(errors / units)[draws].mean(axis=1)",
     "the interval belongs to another figure"),
    ("scoring.py", "np.sum(errors) / np.sum(units)", "np.mean(np.asarray(errors) / np.asarray(units))", "short clips weigh too much"),
    ("mixing.py", "10 ** (snr_db / 10)) ** 0.5\n    mix", "10 ** (-snr_db / 10)) ** 0.5\n    mix", "mild and strong noise swap"),
    ("mixing.py", "float(power[power > np.percentile(power, 95) * 10 ** (-30 / 10)].mean())", "float(power.mean())",
     "pauses count as speech"),
    ("mixing.py", '"test": (60.0, 300.0)', '"test": (0.0, 300.0)', "test clips reuse the threshold noise"),
    ("loudness.py", "RUN = 5", "RUN = 1", "a click counts as the start of speech"),
    ("gate.py", "if false_stops <= allowed:", "if true_stops_ok := True:", "no limit on stopping good sentences"),
    ("gate.py", "right / bad.sum()", "right / stopped.sum()", "caught share is mixed up with right share"),
    ("gate.py", "(low[:, None] < high)", "(low[:, None] > high)", "the ranking is upside down"),
    ("gate.py", "top = np.bincount(groups, (flag & base).astype(float), clips)",
     "top = np.bincount(np.random.default_rng(0).permutation(groups), (flag & base).astype(float), clips)",
     "conditions of one clip are treated as separate clips"),
    ("gate.py", "[:number]] = True", "[-number:]] = True", "the loudest recordings are stopped instead of the quietest"),
    ("engines.py", "else float(np.exp(mean))", "else 1 + mean", "confidence is no longer a mean probability"),
    ("engines.py", 'mean is None or not output["text"].strip()', "mean is None", "an empty text can look certain"),
    ("sound.py", "1::2] ** 2, 1, atol=1e-3)", "1::2] ** 2, 1, atol=9)", "trained weights pass for position tables"),
    ("compare.py", 'a["text"] == b["text"]', "True", "a second run always seems to agree"),
    ("speed.py", "clock = max(clock, heard) + took", "clock = heard + took", "a late chunk does not delay the next"),
    ("speed.py", "if characters and first is None:", "if first is None:", "an empty text counts as the first character"),
    ("sampling.py", 'for key in ("clip", "file", "sentence", "reference", "sha256"):', 'for key in ("clip", "file"):',
     "a sentence shared by both sets goes unnoticed"),
    ("sampling.py", "and not BRACKETED_LATIN.search(r[\"reference\"])", "", "names in brackets are drawn"),
    ("summary.py", 'interval(s["errors"], s["units"], draws)', 'interval(s["sub"], s["units"], draws)',
     "the table shows an interval for the wrong count"),
    ("report.py", "points(total['added'])} points", "points(-total['added'])} points",
     "the sign of the compression cost flips"),
    ("tune/lists.py", 'assert not known & {r["text"] for r in train}', 'assert True or {r["text"] for r in train}', "a test sentence may be trained on"),
    ("tune/lists.py", "assert not readers & {r[\"reader\"] for r in hold} and", "assert", "a tuning reader may be trained on"),
    ("tune/lists.py", 'if re.search(r"(?<![\\d.])2(?![\\d.%])', 'if re.search(r"(?<![\\d.])7(?![\\d.%])', "labels say 二 where the reader said 两"),
    ("tune/data.py", "speech_power(voice) / 10 ** (strength / 10)", "speech_power(voice) / 10 ** (strength / 20)", "the noise is not as strong as asked for"),
    ("tune/data.py", 'RANGES = {"places": (-10.0, 15.0)', 'RANGES = {"places": (-30.0, 15.0)', "noise far outside the stated range"),
    ("tune/data.py", "voice = speech.read(i) * 10 ** (same.uniform", "voice = speech.read(i) * 10 ** ((same if noise is None else extra).uniform", "the control run hears another loudness"),
    ("tune/data.py", "for number in range(first, len(batches)):", "for number in range(0, len(batches)):", "a restarted run begins the pass again"),
    ("tune/data.py", "rng = np.random.default_rng([SEED, epoch])", "rng = np.random.default_rng([SEED, 0])", "every pass has the same order"),
    ("tune/noises.py", '"test": (60, 300)}', '"test": (0, 300)}', "the metro test reuses noise from tuning"),
    ("tune/export.py", "return table - table.mean(axis=1, keepdims=True)", "return table - table.mean(axis=0, keepdims=True)", "the repair changes the model"),
    ("tune/denoise.py", "(1 - share) * original + share * filtered", "share * original + (1 - share) * filtered", "the share of the filter is turned around"),
    ("tune/score.py", 'cer(e, u), "low"', 'cer(u, e), "low"', "the rate is upside down"),
    ("tune/score.py", "1 - a.sum() / b.sum()", "(b.sum() - a.sum()) / self.units.sum()", "points are sold as a share"),
    ("tune/score.py", 'fewer["share"] >= LIMITS["A"] and s.gap(MAIN, BASE, STRONG)["high"] < 0', 'fewer["share"] >= LIMITS["A"]', "the main mark ignores its interval"),
    ("tune/score.py", 'noise = s.fewer(MAIN, BASE, STRONG), s.gap(SHORT, "control-int8", STRONG)', 'noise = s.fewer(MAIN, BASE, STRONG), s.gap(SHORT, BASE, STRONG)', "the control run is not used"),
    ("tune/score.py", '"passed": errors_ok and size_ok}', '"passed": errors_ok or size_ok}', "one half of a mark is enough"),
    ("tune/score.py", 'gain["points"] <= -LIMITS["G"][0]', 'gain["points"] <= LIMITS["G"][0]', "a filter that makes things worse passes"),
    ("tune/report.py", 'return "passed" if passed else "**missed**"', 'return "passed"', "the README hides a missed mark"),
    ("large/data.py", "NOISY_SHARE = 0.7", "NOISY_SHARE = 0.95", "almost no sentence stays clean"),
    ("large/data.py", 'np.random.default_rng([SEED, 1, number])', 'np.random.default_rng()', "a restart hears other noise"),
    ("large/data.py", "speed = rng.uniform(*SPEED)", "speed, noise = rng.uniform(*SPEED), None; length = length - 1", "the noise is one sample too short"),
    ("large/data.py", "/ 10 ** (rng.uniform(*strength) / 10))", "/ 10 ** (rng.uniform(*RANGES['voices']) / 10))", "all noise is as weak as voices"),
    ("large/data.py", "rng.uniform(-GUST / 2, GUST / 2, points)", "rng.uniform(-GUST, GUST, points)", "gusts are twice as strong"),
    ("large/data.py", "seconds, 1000 * k))", "seconds, 0))", "every pass has the same order"),
    ("large/data.py", "len(out) % ENGLISH_EVERY == ENGLISH_EVERY - 1", "len(out) % ENGLISH_EVERY == 1", "English comes at another place"),
    ("large/data.py", "longest_then * (len(batch) + 1) > seconds", "longest * len(batch) > seconds", "a batch grows too long for the card"),
    ("large/prepare.py", 'return "".join(normalise(text))', 'return text', "2000 and 两千 are two sentences"),
    ("large/prepare.py", 'return out | {plain(c["reference"]) for c in read_json(LISTS / "test.json")}', "return out", "the new test may be in the training"),
    ("large/prepare.py", "return name, text if clean and text else None", "return name, text or None", "K歌 becomes 歌"),
    ("large/english.py", "min(n, want.get(w, 0))", "min(n, 1)", "every English word counts as right"),
    ("large/score.py", "1 - a.sum() / b.sum()", "(b - a).sum() / units.sum()", "points are shown as a share"),
    ("large/score.py", '{"strong": STRONG, "seven": CONDITIONS}', '{"strong": CONDITIONS, "seven": CONDITIONS}', "strong noise is the mean of everything"),
    ("large/sets.py", 'assert not sets[a] & sets[b], f"in {a} and in {b}: {sets[a] & sets[b]}"', "pass", "a noise recording may be in two sets"),
    ("large/sets.py", 'assert used <= sets[name], f"{name} uses {used - sets[name]}"', "pass", "a mix may use a recording of another set"),
    ("large/sets.py", 'assert not said[a] & said[b], f"a sentence is in {a} and in {b}"', "pass", "a sentence may be in two sets"),
    ("large/judge.py", "np.random.default_rng(SEED).integers(0, len(self.sentences), (ROUNDS, len(self.sentences)))",
     "np.random.default_rng(SEED).integers(0, 1, (ROUNDS, len(self.sentences)))", "the interval draws one sentence only"),
    ("large/judge.py", 'result["strong"]["fewer"] >= GATE and result["strong"]["high"] < 0', 'result["strong"]["fewer"] >= GATE', "the gate ignores the interval"),
    ("large/judge.py", '"mild noise": result["mild"]["points"] <= MILD_LIMIT', '"mild noise": result["quiet"]["points"] <= MILD_LIMIT', "mild noise is not looked at"),
    ("large/judge.py", '"English": words >= ENGLISH_SHARE * base_words', '"English": words >= 0', "English may be lost"),
    ("large/judge.py", 'return next(n for n in kept if results[n]["strong"]["rate"] <= best + SAME)', 'return next(n for n in reversed(kept) if results[n]["strong"]["rate"] <= best + SAME)',
     "of two alike the more involved one is taken"),
    ("large/judge.py", 'words[n] >= base_words - ENGLISH_LOSS]', 'words[n] >= 0]', "a recipe that loses English can be picked"),
    ("large/blank.py", "bias[BLANK] -= amount", "bias[BLANK] += amount", "the blank becomes more likely"),
    ("large/closed.py", 'assert not target.exists(), "the closed test has been judged already"', "", "the closed test can be judged again"),
    ("large/closed.py", 'best["strong"]["fewer"] >= WORTH and best["strong"]["high"] < 0', 'shipped["strong"]["fewer"] >= WORTH', "the training is judged against the file as shipped"),
    ("large/closed.py", 'shipped["mild"]["points"] <= MILD_LIMIT', 'shipped["quiet"]["points"] <= MILD_LIMIT', "mild noise is not looked at"),
    ("large/closed.py", "add_noise(voice, piece, db)", "add_noise(voice, piece, 5)", "every noise has the same strength"),
    ("large/live.py", 'assert (args.name, args.blank) in SYSTEMS', 'assert (args.name, args.blank) in SYSTEMS or args.name', "any system may listen to the closed test"),
    ("large/blank.py", "bias[BLANK] -= amount", "bias -= amount", "every character is lowered, so nothing changes"),
    ("large/blank.py", "assert len(users) == 1", "assert len(users) >= 1", "a number that something else uses is changed"),
    ("large/data.py", '"voices": 0.15}, "hard": 0.6}', '"voices": 0.15}, "hard": 0.1}', "the hard mixture is not hard"),
    ("large/data.py", 'if not r[0].startswith("STRAFFIC")]', "if True]", "the first mixture has street traffic too"),
    ("large/report.py", "'fewer' if r['fewer'] >= 0 else 'more'", "'fewer'", "more errors are called fewer"),
    ("large/report.py", 'number(best[c]["base"])', 'number(best[c]["rate"])', "the wrong model stands in the column of the best setting"),
    ("large/report.py", 'older = b["strong"]["fewer"]', 'older = a["strong"]["fewer"]', "the older wording of the goal is judged against the file as shipped"),
    ("large/kinds.py", '"del": "missing", "sub": "written wrongly"', '"del": "written wrongly", "sub": "missing"', "missing and wrong are mixed up"),
    ("large/card.py", "place += row[\"frames\"]\n", "place += 0\n", "every sentence gets the first lesson"),
    ("large/card.py", "            free_since = None\n            if not said", "            if not said", "a short quiet moment before counts for the five minutes"),
    ("large/card.py", 'if not only or r["corpus"] == only', "if True", "the control without FLEURS has FLEURS in it"),
    ("large/card.py", "count = min(count, frames)", "count = frames", "a lesson runs on into the next sentence"),
    ("large/chance.py", "(reached - OTHER_SENTENCES - GOAL)", "(reached - GOAL)", "nothing is taken off for other sentences"),
    ("large/chance.py", "(q - freedom) / scale", "q / scale", "chance counts as a difference between recordings"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1, help="so many breaks side by side, each in a copy of its own")
    parser.add_argument("--only", help="only breaks whose file or meaning holds this; nothing is written")
    args = parser.parse_args()
    jobs, changes = args.jobs, [c for c in CHANGES if not args.only or args.only in c[0] or args.only in c[3]]
    with tempfile.TemporaryDirectory() as folder:
        copies: queue.Queue = queue.Queue()
        for k in range(jobs):
            shutil.copytree(ROOT, Path(folder) / f"repo-{k}", ignore=shutil.ignore_patterns(".git", ".venv", "data", "models", "work", "audio", "__pycache__", ".pytest_cache"))
            copies.put(Path(folder) / f"repo-{k}")
        # No planted mistake may reach real sounds, models or texts: the working folder is an empty one.
        (Path(folder) / "empty").mkdir()
        surroundings = {**os.environ, "ASR_WORK": str(Path(folder) / "empty")}

        def where(copy: Path, file: str) -> Path:
            return copy / file if file.startswith(("tune/", "large/")) else copy / "asrcheck" / file

        def tests_pass(copy: Path, file: str = "") -> tuple[bool, str]:
            # The comparison with the saved results would catch nearly everything. It is left out for the
            # basic modules, so that a small test with a clear name has to do the work.
            saved = ["--ignore=tests/test_report.py", "--ignore=tests/test_tune_report.py", "--ignore=tests/test_large_report.py"]
            skip = [] if file in ("", "summary.py", "report.py", "tune/report.py", "large/report.py", "large/kinds.py") else saved
            run = subprocess.run([sys.executable, "-B", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *skip], cwd=copy, env=surroundings,
                                 capture_output=True, text=True, encoding="utf-8", errors="replace")
            failed = [line.split(" ")[1].split(" - ")[0] for line in run.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
            assert run.returncode in (0, 1), f"pytest did not run: {run.stdout[-300:]}{run.stderr[-300:]}"
            return run.returncode == 0, failed[0] if failed else ""

        def one(change: tuple[str, str, str, str]) -> dict:
            file, find, put, meaning = change
            copy = copies.get()
            try:
                path = where(copy, file)
                original = path.read_text(encoding="utf-8")
                path.write_text(original.replace(find, put), encoding="utf-8", newline="\n")
                try:
                    passed, first = tests_pass(copy, file)
                finally:
                    path.write_text(original, encoding="utf-8", newline="\n")
            finally:
                copies.put(copy)
            print("caught" if not passed else "MISSED", "-", meaning, "-", first, flush=True)
            return {"file": file, "broken": meaning, "caught": not passed, "by": first}

        first_copy = copies.queue[0]
        for file, find, _, _ in changes:
            found = where(first_copy, file).read_text(encoding="utf-8").count(find)
            assert found == 1, f"{file}: found {found} times: {find}"
        assert tests_pass(first_copy)[0], "the tests must pass before anything is broken"
        with ThreadPoolExecutor(jobs) as pool:
            results = list(pool.map(one, changes))  # in the order of the list
        assert all(tests_pass(c)[0] for c in list(copies.queue)), "a break was not taken back"
    caught = sum(r["caught"] for r in results)
    if not args.only:
        (ROOT / "results" / "mutation_check.json").write_text(
            json.dumps({"changes": len(results), "caught": caught, "details": results}, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8", newline="\n")
    print(f"{caught} of {len(results)} caught")
    sys.exit(caught != len(results))


if __name__ == "__main__":
    main()
