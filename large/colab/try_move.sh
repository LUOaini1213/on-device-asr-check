# Set ASR_WORK to the folder of the small set (small_set.py). A tiny run with the real model, stopped on purpose. First argument: "begin" on one machine, "end" on the next.
#   begin: 12 steps, killed hard after step 8 was saved, gone on from the full state; the small copy of step 8 is cut into pieces
#   end:   the pieces are put together on a new machine and the run goes on from step 8 to the end
set -uo pipefail
P="$VENV/bin/python -W ignore"
R="$ASR_WORK/work/v3/runs"
O="--rate 0.0002 --batch 60 --steps 12 --save-every 4"
if [ "$1" = begin ]; then
  rm -rf "$R/tiny"
  $P -m large.train tiny $O > /tmp/tiny.txt 2>&1 & p=$!
  until grep -q "'step': 10" /tmp/tiny.txt || ! kill -0 $p; do sleep 0.2; done
  kill -9 $p; sleep 2; grep -v "WARNING\|INFO" /tmp/tiny.txt | tail -3
  $P -m large.carry split "$R/tiny/carry.pt" /content/pieces 9
  $P -m large.train tiny $O 2>&1 | grep -v "WARNING\|INFO" | tail -4
else
  $P -m large.carry join "$2" "$R/tiny/carry.pt"
  $P -m large.train tiny $O 2>&1 | grep -v "WARNING\|INFO" | tail -4
fi
ls -la "$R/tiny"
