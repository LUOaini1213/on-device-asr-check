"""Break the code on purpose, one place at a time, and check that a test goes red each time.

    python tools/mutation_check.py      # about a minute; writes results/mutation_check.json
"""
import json
import shutil
import subprocess
import sys
import tempfile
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
]


def main() -> None:
    results = []
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "repo"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", ".venv", "data", "models", "work", "audio", "__pycache__", ".pytest_cache"))

        def tests_pass(file: str = "") -> tuple[bool, str]:
            # The comparison with the saved results would catch nearly everything. It is left out for the
            # basic modules, so that a small test with a clear name has to do the work.
            skip = [] if file in ("", "summary.py", "report.py") else ["--ignore=tests/test_report.py"]
            run = subprocess.run([sys.executable, "-B", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *skip], cwd=copy,
                                 capture_output=True, text=True, encoding="utf-8", errors="replace")
            failed = [line.split(" ")[1].split(" - ")[0] for line in run.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
            return run.returncode == 0, failed[0] if failed else ""

        for file, find, _, _ in CHANGES:
            found = (copy / "asrcheck" / file).read_text(encoding="utf-8").count(find)
            assert found == 1, f"{file}: found {found} times: {find}"
        assert tests_pass()[0], "the tests must pass before anything is broken"
        for file, find, put, meaning in CHANGES:
            path = copy / "asrcheck" / file
            original = path.read_text(encoding="utf-8")
            path.write_text(original.replace(find, put), encoding="utf-8", newline="\n")
            passed, first = tests_pass(file)
            path.write_text(original, encoding="utf-8", newline="\n")
            results.append({"file": file, "broken": meaning, "caught": not passed, "by": first})
            print("caught" if not passed else "MISSED", "-", meaning, "-", first, flush=True)
    caught = sum(r["caught"] for r in results)
    (ROOT / "results" / "mutation_check.json").write_text(
        json.dumps({"changes": len(results), "caught": caught, "details": results}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print(f"{caught} of {len(results)} caught")
    sys.exit(caught != len(results))


if __name__ == "__main__":
    main()
