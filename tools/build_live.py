"""Build the data of docs/live: eight test recordings, what both models wrote, and the model files for a local try.

    python tools/build_live.py              # clips.js and the sound files; needs the mixed test recordings
    python tools/build_live.py --text       # clips.js only, from the saved outputs
    python tools/build_live.py --models     # copies both models to docs/live/models, which git ignores

Which recordings: the first eight of the test list that are shorter than 9 seconds and whose sentence has no digits or
Latin letters, because the page compares characters and does not write out numbers. Their conditions are fixed below.
"""
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from asrcheck.textnorm import normalise  # noqa: E402
from tune.listen import SYSTEMS  # noqa: E402
from tune.paths import LISTS, MODELS, read_json  # noqa: E402
from tune.score import outputs_of  # noqa: E402

LIVE = ROOT / "docs" / "live"
CONDITIONS = ("street_strong", "metro_strong", "wind_strong", "street_mild", "metro_mild", "wind_mild", "street_strong", "quiet")
LONGEST = 9.0
MODELS_SHOWN = {"before": "published-int8", "after": "trained-int8"}
FILES = {"published-640.int8.onnx": SYSTEMS["published-int8"][1], "trained-640.int8.onnx": SYSTEMS["trained-int8"][1],
         "tokens.txt": MODELS / "small2026" / "tokens.txt"}


def shown() -> list[dict]:
    plain = [c for c in read_json(LISTS / "test.json") if c["seconds"] < LONGEST and not re.search(r"[0-9A-Za-z]", c["reference"])]
    return [{**c, "condition": condition} for c, condition in zip(plain, CONDITIONS)]


def written(system: str) -> dict:
    lines = outputs_of(system).read_text(encoding="utf-8").splitlines()
    return {(r["condition"], r["clip"]): r["text"] for r in map(json.loads, lines)}


def data() -> dict:
    texts = {side: written(system) for side, system in MODELS_SHOWN.items()}
    sizes = read_json(ROOT / "results" / "v2" / "sizes.json")["bytes"]
    fewer = read_json(ROOT / "results" / "v2" / "summary.json")["fewer"]["trained_than_published"]["share"]
    return {"fewer_errors_percent": round(100 * fewer), "bytes": sum(sizes[s] for s in MODELS_SHOWN.values()), "clips": [
        {"number": k, "file": f"{c['clip']}_{c['condition']}.wav", "condition": c["condition"], "text": c["reference"].strip(), "units": normalise(c["reference"]),
         "written": {side: table[c["condition"], c["clip"]] for side, table in texts.items()}} for k, c in enumerate(shown(), 1)]}


def main() -> None:
    if "--models" in sys.argv:
        (LIVE / "models").mkdir(exist_ok=True)
        for name, source in FILES.items():
            shutil.copyfile(source, LIVE / "models" / name)
            print(name, f"{source.stat().st_size / 1e6:.1f} MB")
        return
    if "--text" not in sys.argv:
        from tune.noises import AUDIO

        (LIVE / "clips").mkdir(exist_ok=True)
        for c in shown():
            shutil.copyfile(AUDIO / "test" / c["condition"] / f"{c['clip']}.wav", LIVE / "clips" / f"{c['clip']}_{c['condition']}.wav")
    text = "window.CLIPS = " + json.dumps(data(), ensure_ascii=False, indent=1) + ";\n"
    (LIVE / "clips.js").write_text(text, encoding="utf-8", newline="\n")
    print("clips.js written,", sum(p.stat().st_size for p in (LIVE / "clips").glob("*.wav")) // 1000, "kB of sound")


if __name__ == "__main__":
    main()
