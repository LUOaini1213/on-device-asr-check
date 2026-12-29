# Training speech and the sentences of the new test: OpenSLR 18, 33 and 93, 38 GiB. One archive at a time, deleted when it has been read.
set -euo pipefail
P="$VENV/bin/python -W ignore"
D="$ASR_WORK/data"
get() { $P scripts/fetch_big.py "$1/$3" "$D/$2/$3" "$4"; }  # number of the resource, folder, file, bytes
date
if [ ! -f results/v3/lists/test.json ]; then  # the list is drawn once; training only needs to know its sentences
  get 18 thchs30 data_thchs30.tgz 6453425169; date
  $P -m large.prepare test
  rm "$D/thchs30/data_thchs30.tgz"; date
fi
get 33 aishell data_aishell.tgz 15582913665; date
get 93 aishell3 data_aishell3.tgz 19057141777; date
$P -m large.prepare speech
rm "$D/aishell/data_aishell.tgz" "$D/aishell3/data_aishell3.tgz"
date; df -h "$ASR_WORK" | tail -1
