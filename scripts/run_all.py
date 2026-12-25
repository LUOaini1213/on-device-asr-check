"""Everything from download to README and page, in order. Finished parts are skipped.

    python scripts/run_all.py            # about 2 GB of downloads and some hours on a laptop processor
    python scripts/run_all.py --score    # only score the saved outputs again and rebuild README and page
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [["scripts/fetch.py"], ["-m", "asrcheck.sampling"], ["-m", "asrcheck.mixing"], ["-m", "asrcheck.sound"],
         ["-m", "asrcheck.recognise"], ["scripts/whisper_beam5.py"], ["-m", "asrcheck.speed"]]
SCORE = [["-m", "asrcheck.summary"], ["tools/build_page.py"] + (["--no-audio"] if "--score" in sys.argv else [])]

for step in SCORE if "--score" in sys.argv else STEPS + SCORE:
    print("==", " ".join(step), flush=True)
    # The Whisper files come from the Hugging Face cache; this lets the first run fill it.
    subprocess.run([sys.executable, *step], cwd=ROOT, check=True, env=dict(os.environ, ASR_FETCH_WHISPER="1"))
