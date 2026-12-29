# The small model's session (docs/design.md, section 39). First argument: the mixture of noise that won for the large model ("first" or "hard").
# As before, the weights of every run go home before anything else happens.
set -uo pipefail
P="$VENV/bin/python -W ignore"
R="$ASR_WORK/work/v3/runs"; T="$ASR_WORK/work/v3/texts/choosing"; H=/content/out/home; recipe="$1"
mkdir -p "$H" "$T"
home() {  # name, file with weights (101 MB, in 32 bits as they are)
  box="$H/box-$1"; rm -rf "$box"; mkdir -p "$box"; cp "$2" "$box/$1.pt"
  for r in "$R"/*/; do cp "$r/log.jsonl" "$box/log-$(basename "$r").jsonl" 2>/dev/null; done; cp "$T"/*.jsonl "$box/" 2>/dev/null; cp -r results/v3/choosing "$box/judged" 2>/dev/null
  (cd "$box" && python3 -m zipfile -c "$H/$1.zip" ./*); rm -rf "$box"
  echo "BRING $H/$1.zip $(sha256sum "$H/$1.zip" | cut -c1-16) $(date +%H:%M)"
  until [ -f "$H/$1.home" ]; do sleep 2; done
  echo "$1 is home $(date +%H:%M)"; rm "$H/$1.zip"
}
run() { name="$1"; shift; [ -f "$R/$name/mean.pt" ] || $P -m large.small train "$name" --batch 320 "$@" 2>&1 | grep --line-buffered -v "WARNING:root\|INFO"; }
listen() { name="$1"; shift; $P -m large.small hear "$name" choosing "$@"; $P -m large.judge choosing "$name" --base small-start --keep; }

# 1. The rate, 250 steps each.
for rate in 0.0005 0.00015; do run "small-$rate" --rate $rate --steps 250 --recipe "$recipe"; home "small-$rate" "$R/small-$rate/mean.pt"; listen "small-$rate" --weights "$R/small-$rate/mean.pt"; done
rate=$($P -m large.judge pick small-0.0005 small-0.00015 --base small-start | tee /dev/stderr | sed -n 's/^PICKED small-//p'); [ "$rate" = None ] && rate=0.0005
# 2. One pass with noise, mixed with the start.
run small-noisy --rate "$rate" --recipe "$recipe"; home small-noisy "$R/small-noisy/mean.pt"
for share in 1.0 0.75 0.5 0.25; do listen "small-noisy-$share" --weights "$R/small-noisy/mean.pt" --share $share --save "$R/small-noisy-$share.pt"; done
$P -m large.judge pick small-noisy-1.0 small-noisy-0.75 small-noisy-0.5 small-noisy-0.25 --base small-start
# 3. If the card is still there: the control, the same pass without noise, with the same shares.
run small-clean --rate "$rate" --clean; home small-clean "$R/small-clean/mean.pt"
for share in 1.0 0.75 0.5 0.25; do listen "small-clean-$share" --weights "$R/small-clean/mean.pt" --share $share; done
home small-texts "$R/small-noisy/mean.pt"
echo "SESSION DONE"; date
