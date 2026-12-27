# After the main run: the mean of its last quarter, mixed with the start, 50, 75 and 100% trained; which share is chosen is said in the design.
set -uo pipefail
P="$VENV/bin/python -W ignore"
R="$ASR_WORK/work/v3/runs/main"
for share in 1.0 0.75 0.5; do
  $P -m large.hear "main-$share" tuning --weights "$R/part-7.pt" "$R/part-8.pt" --share "$share" --save "$R/mixed-$share.pt"
done
$P -m large.score main-1.0 main-0.75 main-0.5 --keep
