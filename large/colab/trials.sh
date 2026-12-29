# The short trials of the learning rate: 250 steps each on the same first batches, then listening and counting. Finished ones are not repeated.
#   bash large/colab/trials.sh 0.0002 0.0006 0.00006
set -uo pipefail
P="$VENV/bin/python -W ignore"
for rate in "$@"; do
  name="trial-$rate"
  [ -f "$ASR_WORK/work/v3/runs/$name/last.pt" ] || $P -m large.train "$name" --rate "$rate" --batch 240 --steps 250 --save-every 125
  [ -f "$ASR_WORK/work/v3/texts/tuning/$name.jsonl" ] || $P -m large.hear "$name" tuning --weights "$ASR_WORK/work/v3/runs/$name/last.pt"
  $P -m large.score "$name" --keep
  rm -f "$ASR_WORK/work/v3/runs/$name/state.pt" "$ASR_WORK/work/v3/runs/$name/"part-*.pt
done
