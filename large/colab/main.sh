# The main run. The same command goes on after a stop, from the full state or, on another machine, from the small copy.
#   bash large/colab/main.sh 0.0002
set -uo pipefail
P="$VENV/bin/python -W ignore"
for try in 1 2 3 4 5; do
  $P -m large.train main --rate "$1" --batch 240
  [ -f "$ASR_WORK/work/v3/runs/main/last.pt" ] && break
  sleep 20
done
