"""Build docs/index.html, docs/data.js, docs/noise.svg and the sound files.

    python tools/build_page.py            # needs ffmpeg and work/audio
    python tools/build_page.py --no-audio # only the text and the charts

The sentences on the page are not picked by hand: the first eight test recordings under 12 seconds.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from asrcheck import chart, report  # noqa: E402
from asrcheck.engines import MODELS  # noqa: E402
from asrcheck.mixing import CONDITIONS  # noqa: E402
from asrcheck.sampling import AUDIO  # noqa: E402
from asrcheck.scoring import align  # noqa: E402
from asrcheck.summary import load  # noqa: E402
from asrcheck.textnorm import normalise  # noqa: E402

DOCS = ROOT / "docs"
SHOWN, LONGEST = 8, 12.0


def shown_clips(clips: list[dict]) -> list[dict]:
    return [c for c in clips if c["split"] == "test" and c["seconds"] < LONGEST][:SHOWN]


def merge(path: list[tuple[str, str, str]]) -> list[list[str]]:
    """Neighbouring correct characters become one piece, so the file stays small."""
    pieces: list[list[str]] = []
    for kind, ref, hyp in path:
        if kind == "ok" and pieces and pieces[-1][0] == "ok" and not (ref + pieces[-1][1]).isascii():
            pieces[-1][1] += ref
            pieces[-1][2] += hyp
        else:
            pieces.append([kind, ref, hyp])
    return pieces


def page_data(summary: dict, clips: list[dict], outputs: dict) -> dict:
    cuts = {m: summary["repeat_rule"][m]["confidence"]["threshold"] for m in MODELS}
    shown = []
    for clip in shown_clips(clips):
        ref = normalise(clip["reference"])
        written = {}
        for model in MODELS:
            for condition in CONDITIONS:
                row = outputs[model][condition, clip["clip"]]
                path = align(ref, normalise(row["text"]))
                written.setdefault(condition, {})[model] = {
                    "pieces": merge(path), "errors": sum(kind != "ok" for kind, _, _ in path),
                    "units": len(ref), "confidence": round(row["confidence"], 2),
                    "ask": row["confidence"] < cuts[model]}
        shown.append({"clip": clip["clip"], "seconds": clip["seconds"], "text": clip["reference"], "written": written})
    return {"clips": shown}


def encode(clips: list[dict]) -> int:
    folder = DOCS / "audio"
    folder.mkdir(exist_ok=True)
    total = 0
    for clip in shown_clips(clips):
        for condition in CONDITIONS:
            out = folder / f"{clip['clip']}_{condition}.mp3"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(AUDIO / condition / f"{clip['clip']}.wav"),
                            "-ac", "1", "-ar", "16000", "-b:a", "40k", "-map_metadata", "-1", "-fflags", "+bitexact",
                            "-metadata", "title=Google FLEURS recording" + ("" if condition == "quiet" else " with DEMAND noise added"),
                            "-metadata", "copyright=CC BY 4.0", str(out)], check=True)
            total += out.stat().st_size
    return total


def main() -> None:
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    clips, outputs = load()
    if "--no-audio" not in sys.argv:
        print(f"sound: {encode(clips) / 1e6:.1f} MB for {SHOWN} sentences in {len(CONDITIONS)} conditions")
    data = json.dumps(page_data(summary, clips, outputs), ensure_ascii=False, separators=(",", ":"))
    page = (ROOT / "tools" / "page_template.html").read_text(encoding="utf-8")
    page = page.replace("<!--CHART-->", chart.page_svgs(summary["error_rates"]))
    page = report.fill_page(page, summary)
    for path, text in ((DOCS / "data.js", f"window.DATA={data};\n"), (DOCS / "index.html", page),
                       (DOCS / "noise.svg", chart.readme_svg(summary["error_rates"]))):
        path.write_text(text, encoding="utf-8", newline="\n")
        print(path.name, f"{path.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
