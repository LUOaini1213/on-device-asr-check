"""Make the choices of the second version on the tuning set, each by a rule from the design.

    python -m tune.choose rate                  # learning rate: export both trials, listen, keep the better one
    python -m tune.choose passes clean          # average of the last 1, 2 or 4 passes
    python -m tune.choose passes noisy
    python -m tune.choose passes noisy-long
    python -m tune.choose run                   # which noisy run is exported; the long one only if it is there
    python -m tune.choose files                 # which 8-bit file, is there a 4-bit file, which step

Listening runs in the environment of the first version, exporting in the one with PyTorch: LISTEN_PYTHON names the
first, this program runs in the second. Results go to results/v2/choices.json.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tune.listen import rates
from tune.noises import CONDITIONS, STRONG
from tune.paths import MODELS, RESULTS, ROOT, RUNS, read_json, write_json

CHOICES = RESULTS / "choices.json"
OWN = MODELS / "own"
RATES = (0.0045, 0.0015, 0.0005)
AVERAGES = (1, 2, 4)
SAME = 0.001  # within 0.1 points the smaller file wins
FOUR_BIT_LIMIT, STEP_LIMIT = 0.010, 0.010


def note(key: str, value) -> None:
    every = read_json(CHOICES) if CHOICES.exists() else {}
    every[key] = value
    write_json(CHOICES, every)


def run_python(python: str, *arguments: str) -> None:
    subprocess.run([python, "-W", "ignore", "-m", *arguments], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)


def export(weights: Path, name: str, chunk: int = 32, small: bool = False) -> None:
    run_python(sys.executable, "tune.export", str(weights), name, "--chunk", str(chunk), *(["--compress"] if small else []))


def listen(files: dict[str, Path], only=()) -> dict[str, dict[str, float]]:
    """Error rates of files on the tuning set."""
    def one(item):
        run_python(os.environ.get("LISTEN_PYTHON", sys.executable), "tune.listen", "tuning", "--file", f"{item[0]}={item[1]}", *(["--only", *only] if only else []))

    with ThreadPoolExecutor(int(os.environ.get("LISTEN_PROCESSES", 1))) as pool:  # several programs of one thread are quicker than one of two
        list(pool.map(one, files.items()))
    return {name: {k: round(v, 5) for k, v in rates(name, "tuning").items()} for name in files}


def pick_file(table: dict[str, dict], sizes: dict[str, int], names) -> str:
    """Fewest errors over the seven conditions; among files within 0.1 points of the best, the smallest."""
    best = min(table[n]["seven"] for n in names)
    return min((n for n in names if table[n]["seven"] <= best + SAME), key=lambda n: sizes[n])


def rate() -> None:
    files = {}
    for value in RATES:
        name = f"trial-{value}"
        export(RUNS / "runs" / name / "last.pt", name)
        files[name] = OWN / f"{name}-640.onnx"
    table = listen(files, STRONG)
    best = min(RATES, key=lambda v: table[f"trial-{v}"]["strong"])
    note("rate", {"chosen": best, "strong_noise": {str(v): table[f"trial-{v}"]["strong"] for v in RATES}})
    write_json(RUNS / "runs" / "rate.json", {"rate": best})
    print("rate", best, table)


def passes(kind: str) -> None:
    folder, files = RUNS / "runs" / kind, {}
    last = max(int(p.stem.split("-")[1]) for p in folder.glob("pass-*.pt"))
    for n in AVERAGES:
        mean = folder / f"mean-{n}.pt"
        run_python(sys.executable, "tune.export", "--average", *(str(folder / f"pass-{e}.pt") for e in range(last - n + 1, last + 1)), "--to", str(mean))
        export(mean, f"{kind}-mean{n}")
        files[f"{kind}-mean{n}"] = OWN / f"{kind}-mean{n}-640.onnx"
    table = listen(files)
    best = min(AVERAGES, key=lambda n: table[f"{kind}-mean{n}"]["seven"])
    (folder / "chosen.pt").write_bytes((folder / f"mean-{best}.pt").read_bytes())
    note(f"passes_{kind}", {"chosen": best, "rates": {str(n): table[f"{kind}-mean{n}"] for n in AVERAGES}})
    print(kind, "average of", best, {n: round(100 * t["seven"], 2) for n, t in table.items()}, {n: round(100 * t["strong"], 2) for n, t in table.items()})


def run() -> None:
    every = read_json(CHOICES)
    table = {kind: every[f"passes_{kind}"]["rates"][str(every[f"passes_{kind}"]["chosen"])] for kind in ("noisy", "noisy-long") if f"passes_{kind}" in every}
    best = min(table, key=lambda k: table[k]["seven"])
    note("run", {"chosen": best, "rates": table})
    print("run", best, {k: (round(100 * t["seven"], 2), round(100 * t["strong"], 2)) for k, t in table.items()})


def files() -> None:
    found, kind = {}, read_json(CHOICES)["run"]["chosen"]
    for chunk in (32, 16):
        step = chunk * 20
        export(RUNS / "runs" / kind / "chosen.pt", kind, chunk, small=True)
        names = {f"{kind}-{step}{ending}": OWN / f"{kind}-{step}{ending}.onnx" for ending in ("", ".int8", ".int8-channel", ".int8-repaired", ".4bit")}
        table = listen(names)
        sizes = {n: p.stat().st_size for n, p in names.items()}
        eight = pick_file(table, sizes, [n for n in names if ".int8" in n])
        found[str(step)] = {"rates": table, "bytes": sizes, "eight_bits": eight,
                            "four_bits_are_kept": table[f"{kind}-{step}.4bit"]["seven"] - table[f"{kind}-{step}"]["seven"] <= FOUR_BIT_LIMIT}
    fast, slow = (found[s]["rates"][found[s]["eight_bits"]]["strong"] for s in ("320", "640"))
    note("files", {**found, "step_chosen": 320 if fast - slow <= STEP_LIMIT else 640, "strong_noise_320_minus_640": round(fast - slow, 5),
                   "conditions": list(CONDITIONS)})
    print({k: v["eight_bits"] for k, v in found.items()}, "step", read_json(CHOICES)["files"]["step_chosen"])
    finish()


def finish() -> None:
    """The control run, the other noisy run and the published weights in the same form; the size of every file that is scored."""
    from tune.denoise import FILES
    from tune.listen import SYSTEMS, files as files_of
    from tune.model import PUBLISHED, START

    for kind in ("clean", "noisy", "noisy-long"):
        if (RUNS / "runs" / kind / "chosen.pt").exists() and not (OWN / f"{kind}-640.int8-repaired.onnx").exists():
            export(RUNS / "runs" / kind / "chosen.pt", kind, 32, small=True)
    for chunk in (32, 16):
        export(PUBLISHED[START], "published", chunk, small=True)
    sizes = {name: sum(p.stat().st_size for p in files_of(name)) for name, (_, path) in SYSTEMS.items() if path.exists()}
    write_json(RESULTS / "sizes.json", {"bytes": {**sizes, **{k: p.stat().st_size for k, p in FILES.items()}}})


if __name__ == "__main__":
    {"rate": rate, "passes": passes, "run": run, "files": files}[sys.argv[1]](*sys.argv[2:])
