"""Pack the code into one notebook for a free graphics machine on Google Colab.

    python -m large.notebook C:/somewhere/large-model.ipynb
    python -m large.notebook C:/somewhere/code.zip            # only the code, for a notebook that is already running
    python -m large.notebook C:/somewhere/light.ipynb --light # without the code: the page stays small, code.zip is brought by hand

The notebook holds the programs, the lists of the second version and nothing else: no speech, no weights, no token. Long work runs beside the
notebook in processes of its own, so a lost connection does not stop it.
"""
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

from tune.paths import ROOT

FOLDERS = ("asrcheck", "tune", "large", "scripts", "results/v2/lists", "results/v3")
FILES = ("results/clips.json", "requirements-large.txt")

INTRO = """# X-ASR, trained further with street, metro and wind noise

The large open streaming recogniser X-ASR (Zipformer transducer, 147 million weights in the encoder, Apache 2.0) is trained further on public Mandarin
speech with recorded noise mixed in. Plan, pass marks and changes are in `docs/design.md`, sections 22 to 33. Nothing is written to Google Drive."""

UNPACK = '''#@title 1. Code, machine, helpers
import base64, hashlib, io, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

BUNDLE = r"""@@"""
data = base64.b85decode("".join(BUNDLE.split()))
assert hashlib.sha256(data).hexdigest() == "##"
CODE, WORK, VENV, OUT = Path("/content/asr"), Path("/content/work"), Path("/content/venv"), Path("/content/out")
for folder in (CODE, OUT):
    folder.mkdir(exist_ok=True)
zipfile.ZipFile(io.BytesIO(data)).extractall(CODE)
PYTHON = f"{VENV}/bin/python -W ignore"
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("UV_", "PIP_")) and k not in ("PYTHONPATH", "LD_PRELOAD", "MPLBACKEND")}
ENV.update(ASR_WORK=str(WORK), VENV=str(VENV), OMP_NUM_THREADS="1", PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
HIDE = "WARNING:root:Clipping|fatal: not a git"


def go(name, command):
    """Start a long job beside the notebook. What it says goes to /content/out/<name>.txt."""
    assert not alive(name), "it is already running"
    text = f"cd {CODE}; {{ {command}; }} 2>&1 | grep --line-buffered -vE '{HIDE}'; echo END ${{PIPESTATUS[0]}}"
    subprocess.Popen(["bash", "-c", f"echo $$ > {OUT}/{name}.pid; {text}"], env=ENV, stdout=(OUT / f"{name}.txt").open("a"),
                     stderr=subprocess.STDOUT, start_new_session=True)


def alive(name):
    pid = OUT / f"{name}.pid"
    state = Path(f"/proc/{pid.read_text().strip()}/stat") if pid.exists() else None
    return bool(state) and state.exists() and state.read_text().rsplit(")", 1)[1].split()[0] != "Z"  # ended, but not yet cleared away


def watch(name, minutes=600, every=1):
    """Show new lines until the job ends."""
    path, place, began, seen = OUT / f"{name}.txt", 0, time.time(), 0
    while True:
        running = alive(name)
        with path.open() as f:
            f.seek(place)
            for line in f:
                if every == 1 or "'step'" not in line or (seen := seen + 1) % every == 0:
                    print(line, end="", flush=True)
            place = f.tell()
        if not running or time.time() - began > 60 * minutes:
            print("still running" if running else f"-- {name} has ended", flush=True)
            return
        time.sleep(5)


def do(name, command):
    go(name, command)
    time.sleep(1)
    watch(name)


print(subprocess.run("nvidia-smi -L; nproc; grep -m1 'model name' /proc/cpuinfo; free -g | head -2; df -h /content | tail -1; date", shell=True, capture_output=True, text=True).stdout)'''

CELLS = [
    ("install", "2. Packages and the publisher's code", 'do("install", "bash large/colab/install.sh")'),
    ("material", "3. Training state, noise and the tuning set", 'do("material", "bash large/colab/material.sh")'),
    ("start", "4. Is the start loaded rightly, and is it the published model?", 'do("start", "bash large/colab/listen_start.sh")'),
    ("speech", "5. Training speech (beside the notebook)", 'go("speech", "bash large/colab/speech.sh")\nwatch("speech", minutes=1)'),
    ("free", "Any other command", 'NAME = "check"  #@param {type:"string"}\nCOMMAND = "ls -la /content/out"  #@param {type:"string"}\n'
     'WAIT = True  #@param {type:"boolean"}\ngo(NAME, COMMAND)\ntime.sleep(1)\nwatch(NAME, minutes=600 if WAIT else 0.1)'),
    ("watch", "Watch a job", 'NAME = "speech"  #@param {type:"string"}\nEVERY = 1  #@param {type:"integer"}\nwatch(NAME, every=EVERY)'),
    ("fetch", "Bring a file to this computer", 'PATH = "/content/out/start.txt"  #@param {type:"string"}\nfrom google.colab import files\n'
     'print(Path(PATH).stat().st_size, hashlib.sha256(Path(PATH).read_bytes()).hexdigest())\nfiles.download(PATH)'),
]


def bundle() -> bytes:
    buffer = io.BytesIO()
    names = [p for f in FOLDERS for p in sorted((ROOT / f).rglob("*")) if p.is_file() and "__pycache__" not in p.parts] + [ROOT / f for f in FILES]
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in names:
            z.writestr(zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), (2026, 12, 27, 0, 0, 0)), p.read_bytes().replace(b"\r\n", b"\n"),
                       zipfile.ZIP_DEFLATED, 9)
    return buffer.getvalue()


LIGHT = """from pathlib import Path as _P
assert _P("/content/code.zip").exists(), "bring code.zip into the files panel first"
data = _P("/content/code.zip").read_bytes()
print(hashlib.sha256(data).hexdigest()[:16])"""


def main() -> None:
    data = bundle()
    if sys.argv[1].endswith(".zip"):  # only the code, to bring a running notebook up to date
        Path(sys.argv[1]).write_bytes(data)
        print(len(data), hashlib.sha256(data).hexdigest())
        return
    text = base64.b85encode(data).decode()
    lines = "\n".join(text[i:i + 160] for i in range(0, len(text), 160))
    unpack = UNPACK
    if "--light" in sys.argv:
        start, end = UNPACK.index('BUNDLE = r'), UNPACK.index('CODE, WORK, VENV')
        unpack = UNPACK[:start] + LIGHT + "\n" + UNPACK[end:]
    # the checksum first: both signs also occur in the packed code
    cells = [("unpack", unpack.replace("##", hashlib.sha256(data).hexdigest()).replace("@@", lines))]
    cells += [(name, f"#@title {title}\n{source}") for name, title, source in CELLS]
    out = [{"cell_type": "markdown", "id": "intro", "metadata": {}, "source": INTRO.splitlines(keepends=True)}]
    for name, source in cells:
        compile(source, name, "exec")
        out.append({"cell_type": "code", "id": name, "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [],
                    "source": source.splitlines(keepends=True)})
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": out, "metadata": {
        "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": [], "name": Path(sys.argv[1]).name},
        "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}}
    Path(sys.argv[1]).write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(len(data), "bytes of code;", Path(sys.argv[1]).stat().st_size, "bytes in all")


if __name__ == "__main__":
    main()
