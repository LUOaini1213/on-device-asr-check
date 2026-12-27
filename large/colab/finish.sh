# After a main run: the mean of its last quarter, mixed with the start, 50, 75 and 100% trained; which one is chosen is said in the design.
#   bash large/colab/finish.sh main-1
set -uo pipefail
P="$VENV/bin/python -W ignore"
R="$ASR_WORK/work/v3/runs/$1"
for share in 1.0 0.75 0.5; do
  $P -m large.hear "$1-$share" tuning --weights "$R/part-7.pt" "$R/part-8.pt" --share "$share" --save "$R/mixed-$share.pt"
done
$P -m large.score "$1-1.0" "$1-0.75" "$1-0.5" --keep
rm -f "$R"/part-[1-6].pt "$R/state.pt"
