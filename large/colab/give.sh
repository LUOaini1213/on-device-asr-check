# The chosen weights as files to take home: the 8-bit files for listening, and the change since the start in 16 bits.
#   bash large/colab/give.sh main-1 1.0
set -euo pipefail
P="$VENV/bin/python -W ignore"
weights="$ASR_WORK/work/v3/runs/$1/mixed-$2.pt"
$P -m large.export "$1" --weights "$weights" > "/tmp/export-$1.txt" 2>&1; tail -2 "/tmp/export-$1.txt"
$P -m large.keep pack "$weights" "/content/out/$1-$2-change.pt"
tar cf "/content/out/$1-$2-int8.tar" -C "$ASR_WORK/models/own/v3" "$1-int8"
sha256sum "/content/out/$1-$2-change.pt" "/content/out/$1-$2-int8.tar"
