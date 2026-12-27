# Training speech and the sentences of the new test: OpenSLR 18, 33 and 93, 38 GiB. One archive at a time, deleted when it has been read.
set -euo pipefail
P="$VENV/bin/python -W ignore"
D="$ASR_WORK/data"
get() {  # name of the resource, folder, file, bytes
  mkdir -p "$D/$2"
  for try in 1 2 3 4 5 6; do
    for host in https://www.openslr.org https://openslr.trmal.net https://openslr.elda.org; do
      [ "$(stat -c %s "$D/$2/$3" 2>/dev/null || echo 0)" = "$4" ] && return 0
      curl -sSfL -C - --speed-limit 200000 --speed-time 60 -o "$D/$2/$3" "$host/resources/$1/$3" || true
    done
  done
  [ "$(stat -c %s "$D/$2/$3")" = "$4" ]
}
date
if [ ! -f "$D/thchs30/test/thchs-249.wav" ]; then
  get 18 thchs30 data_thchs30.tgz 6453425169; date
  $P -m large.prepare test
  rm "$D/thchs30/data_thchs30.tgz"; date
fi
get 33 aishell data_aishell.tgz 15582913665; date
get 93 aishell3 data_aishell3.tgz 19057141777; date
$P -m large.prepare speech
rm "$D/aishell/data_aishell.tgz" "$D/aishell3/data_aishell3.tgz"
date; df -h "$ASR_WORK" | tail -1
