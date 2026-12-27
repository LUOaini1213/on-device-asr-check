# A main run. The same command goes on after a stop, from the full state or, on another machine, from the small copy.
#   bash large/colab/main.sh main-1 0.0002 1
#   bash large/colab/main.sh main-3 0.0002 3
set -uo pipefail
P="$VENV/bin/python -W ignore"
for try in 1 2 3 4 5; do
  $P -m large.train "$1" --rate "$2" --batch 240 --passes "$3" --save-every 300
  [ -f "$ASR_WORK/work/v3/runs/$1/last.pt" ] && break
  sleep 20
done
