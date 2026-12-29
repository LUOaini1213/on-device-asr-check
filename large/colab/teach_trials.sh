# Short trials of the second way of teaching: hear in noise what the untouched start hears without it. Alone, and together with the labels.
set -uo pipefail
P="$VENV/bin/python -W ignore"
R="$ASR_WORK/work/v3/runs"
try() {  # name, further arguments
  name="$1"; shift
  [ -f "$R/$name/last.pt" ] || $P -m large.train "$name" --batch 240 --steps 250 --save-every 250 --teach "$@"
  $P -m large.hear "$name" tuning --weights "$R/$name/last.pt"
  $P -m large.score "$name" --keep --base start
  rm -f "$R/$name/state.pt" "$R/$name/"part-*.pt
}
try teach-only --rate 0.0002
try teach-labels --rate 0.0002 --labels 1
