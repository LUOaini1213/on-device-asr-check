"""Everything from download to README and page, in order.

    python scripts/run_all.py            # about 2.5 GB of downloads and some hours on a laptop processor
    python scripts/run_all.py --score    # only score the saved outputs again and rebuild README and page

The full run lets every model listen again. The new texts go to work/fresh and are held against the saved
ones in results/outputs; the scores are always made from the saved ones. An interrupted run goes on where
it stopped; delete work/fresh to start the listening from the beginning.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [["scripts/fetch.py"], ["-m", "asrcheck.sampling"], ["-m", "asrcheck.mixing"], ["-m", "asrcheck.sound"],
         ["-m", "asrcheck.recognise", "--out", "work/fresh"], ["scripts/silence_cut.py", "--out", "work/fresh"],
         ["-m", "asrcheck.compare", "work/fresh"], ["-m", "asrcheck.speed"]]
only_score = "--score" in sys.argv
# The sound files of the page are saved too. Without ffmpeg they stay as they are.
page = ["tools/build_page.py"] + (["--no-audio"] if only_score or not shutil.which("ffmpeg") else [])

for step in ([] if only_score else STEPS) + [["-m", "asrcheck.summary"], page]:
    print("==", " ".join(step), flush=True)
    # The Whisper files come from the Hugging Face cache; this lets the first run fill it.
    subprocess.run([sys.executable, *step], cwd=ROOT, check=True, env=dict(os.environ, ASR_FETCH_WHISPER="1"))
