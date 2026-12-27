# The public training state and everything for the tuning set, all approved and pinned. No training speech yet.
set -euo pipefail
P="$VENV/bin/python -W ignore"
mkdir -p "$ASR_WORK/data" "$ASR_WORK/models/xasr"
state="$ASR_WORK/models/xasr/pretrained.pt"
if [ ! -f "$ASR_WORK/models/xasr/start.pt" ]; then
  curl -sSfL --retry 8 -C - -o "$state" https://huggingface.co/GilgameshWind/X-ASR-zh-en/resolve/689ff18c584d29910da37b6fe904db0c1489c9d1/streaming_exp/pretrained.pt
  python3 - "$state" <<'S'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    while b := f.read(1 << 24): h.update(b)
print("training state sha256", h.hexdigest())
assert h.hexdigest().startswith("09aac588b3bc5a1c")
S
  $P -m large.public state "$state"
  rm "$state"
fi
$P scripts/fetch.py data/fleurs/dev data/fleurs/test data/demand & a=$!
printf "%s\n" demand/ wind/ rwth/ fleurs/train xasr/ aishell_transcript train/S0088 train/S0100 | xargs -P 4 -I NAME $P scripts/fetch.py --v2 NAME
# The street recordings come from a slow server. Pieces brought by hand (scripts/street_pack.py) take their place if they are there.
if [ -f /content/street-05.bin ]; then
  mkdir -p /content/street; mv /content/street-*.bin /content/street/; $P scripts/street_pack.py unpack /content/street & b=$!
else
  $P scripts/fetch_parts.py street & b=$!
fi
$P scripts/fetch_parts.py points
wait $a
wait $b
(cd "$ASR_WORK/models/xasr" && tar xjf sherpa-onnx-*.tar.bz2)
cp -r results/v2/lists /tmp/lists
# The archive holds a fifth street recording that no version has used. It is kept for the new test, out of reach of the mixes.
mkdir -p "$ASR_WORK/data/chime3_new"
[ -f "$ASR_WORK/data/chime3/BGD_150212_050_STR.CH5.wav" ] && mv "$ASR_WORK/data/chime3/BGD_150212_050_STR.CH5.wav" "$ASR_WORK/data/chime3_new/"
$P -m tune.noises mix tuning
$P -m tune.noises mix test
diff -r results/v2/lists /tmp/lists && echo "the mixes are the ones of the second version"
$P -m large.prepare tuning
$P scripts/street_pack.py sums  # on the laptop: tuning e2930c1859b3ce57e1b5e4ea, test 1fd5c9a6c7db18c58c4311f0
$P -m large.prepare noise
