# Everything the second session needs, side by side: start weights, noise, choosing set; and the training speech.
# The street pieces for the choosing set (scripts/street_pack.py pack ... choosing) must be in /content.
set -uo pipefail
P="$VENV/bin/python -W ignore"
D="$ASR_WORK/data"; M="$ASR_WORK/models/xasr"
mkdir -p "$D" "$M"
bash large/colab/install.sh || exit 1
(bash large/colab/speech.sh > /content/out/speech.txt 2>&1; echo "speech $?" > /content/out/speech.done) &
base() {
  [ -f "$M/start.pt" ] && return 0
  curl -sSfL --retry 8 -o "$M/base.pt" "https://media.githubusercontent.com/media/Gilgamesh-J/X-ASR/838297cd47fed858e6cf72eaf5a52f948a3edd73/X-ASR-zh-en/zipformer/checkpoint/pretrained.pt"
  echo "f5164fa16f2b11f7ceb8b3912557aca8e22c98157c59378242aedb0d46c2d136  $M/base.pt" | sha256sum -c || return 1
  $P -m large.public base "$M/base.pt" && rm "$M/base.pt"
}
base & a=$!
$P scripts/fetch.py data/fleurs/dev data/demand/STRAFFIC & b=$!
printf "%s\n" demand/ wind/ fleurs/train aishell_transcript | xargs -P 4 -I NAME $P scripts/fetch.py --v2 NAME & c=$!
$P scripts/fetch_parts.py points & e=$!
mkdir -p /content/street; mv /content/street-*.bin /content/street/ 2>/dev/null; $P scripts/street_pack.py unpack /content/street
wait $a || exit 1; wait $b || exit 1; wait $c || exit 1; wait $e || exit 1
$P -m large.prepare noise && $P -m large.sets mix choosing && $P scripts/street_pack.py sums choosing  # on the laptop: 1800 2fa02fbffc5d62ea06917d67
$P -m large.sets check && $P -m large.english sounds && $P -m large.english labels
$P -m large.hear start choosing
echo "material ready"; date
until [ -f /content/out/speech.done ]; do sleep 5; done
cat /content/out/speech.done; tail -3 /content/out/speech.txt; date
