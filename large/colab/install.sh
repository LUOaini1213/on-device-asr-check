# Packages and the publisher's code, all at fixed versions. Run from the folder of the code; $ASR_WORK and $VENV are set by the notebook.
set -euo pipefail
which uv || python3 -m pip install -q uv
[ -x "$VENV/bin/python" ] || uv venv --quiet --python 3.11 "$VENV"
uv pip install --quiet --python "$VENV/bin/python" torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --quiet --python "$VENV/bin/python" "k2==1.24.4.dev20261124+cuda12.6.torch2.7.1" -f https://k2-fsa.github.io/k2/cuda.html
uv pip install --quiet --python "$VENV/bin/python" -r requirements-large.txt
mkdir -p "$ASR_WORK/code/xasr"
if [ ! -d "$ASR_WORK/code/icefall" ]; then
  git clone --quiet --filter=blob:none https://github.com/k2-fsa/icefall.git "$ASR_WORK/code/icefall"
  git -C "$ASR_WORK/code/icefall" checkout --quiet bd32d395254517c309a018aab07fcef529167980
fi
"$VENV/bin/python" scripts/fetch_xasr.py
"$VENV/bin/python" -W ignore -c "import sys, torch, k2, lhotse; print(sys.version.split()[0], torch.__version__, k2.__dev_version__, lhotse.__version__, torch.cuda.get_device_name())"
