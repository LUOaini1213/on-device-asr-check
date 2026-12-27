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
  $P -m large.public "$state"
  rm "$state"
fi
$P scripts/fetch.py data/fleurs/dev data/fleurs/test data/demand & a=$!
printf "%s\n" demand/ wind/ rwth/ fleurs/train xasr/ aishell_transcript train/S0088 train/S0100 | xargs -P 4 -I NAME $P scripts/fetch.py --v2 NAME
$P scripts/fetch_parts.py street & b=$!
$P scripts/fetch_parts.py points
wait $a
wait $b
(cd "$ASR_WORK/models/xasr" && tar xjf sherpa-onnx-*.tar.bz2)
cp -r results/v2/lists /tmp/lists
$P -m tune.noises mix tuning
$P -m tune.noises mix test
diff -r results/v2/lists /tmp/lists && echo "the mixes are the ones of the second version"
$P -m large.prepare tuning
$P -m large.prepare noise
