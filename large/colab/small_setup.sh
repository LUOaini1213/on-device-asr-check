# What the small model's session needs beyond second_setup.sh: its start weights, read out of the published ONNX file by version 2's own program,
# which needs the package "zipformer" and therefore an environment of its own.
set -euo pipefail
V2=/content/venv2
[ -x "$V2/bin/python" ] || uv venv --quiet --python 3.11 "$V2"
uv pip install --quiet --python "$V2/bin/python" torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --quiet --python "$V2/bin/python" numpy==1.26.4 scipy pyyaml tqdm psutil
grep -v "^#" requirements-train.txt | grep -v "^kaldi-native-fbank" > /tmp/req2.txt
uv pip install --quiet --no-deps --python "$V2/bin/python" -r /tmp/req2.txt
uv pip install --quiet --python "$V2/bin/python" protobuf flatbuffers sympy
"$V2/bin/python" scripts/fetch.py --v2 small2026/model.pt small2026/ctc-chunk-32-left-128.onnx small2026/tokens.txt
"$V2/bin/python" -W ignore -m tune.recover
"$VENV/bin/python" -W ignore -m large.small labels
"$VENV/bin/python" -W ignore -m large.small hear small-start choosing
"$VENV/bin/python" -W ignore -m large.judge choosing small-start --base small-start | tail -2
