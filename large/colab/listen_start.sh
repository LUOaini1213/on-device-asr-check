# The rule for the start (docs/design.md, section 23): weights, texts of 50 sentences, error rates of both states and of the published file.
set -euo pipefail
P="$VENV/bin/python -W ignore"
$P -m large.start_check weights
$P -m large.export start 2>&1 | grep -v "WARNING\|INFO" | tail -20
$P -m large.start_check texts
$P -m large.hear start tuning
$P -m large.hear start-average tuning --start "$ASR_WORK/models/xasr/average.pt"
