# The changed order of the second session (docs/design.md, section 36, "Changed during the session"): short runs of an eighth of the speech, averaged.
# Starts when second.sh has picked the mixture of noise, and ends second.sh there.
set -uo pipefail
P="$VENV/bin/python -W ignore"
R="$ASR_WORK/work/v3/runs"; T="$ASR_WORK/work/v3/texts/choosing"; H=/content/out/home; L=/content/out
until grep -q "^PICKED" $L/second.txt; do sleep 0.5; done
kill -9 -- "-$(cat $L/second.pid)"; sleep 4; rm -rf "$R/trial-near"
picked=$(sed -n 's/^PICKED //p' $L/second.txt | head -1); [ "$picked" = trial-hard ] && how="--recipe hard" || { picked=trial-first; how=""; }
echo "RECIPE $picked: $how"; date

home() {  # name, weights: the change since the start in 16 bits, with logs and all texts so far
  name="$1"; box="$H/box-$name"; rm -rf "$box"; mkdir -p "$box"
  $P -m large.keep pack "$2" "$box/$name-change16.pt"
  for r in "$R"/*/; do cp "$r/log.jsonl" "$box/log-$(basename "$r").jsonl" 2>/dev/null; done
  cp "$T"/*.jsonl $L/second.txt $L/short.txt "$box/" 2>/dev/null; cp -r results/v3/choosing "$box/judged" 2>/dev/null
  (cd "$box" && python3 -c "
import os, zipfile
with zipfile.ZipFile('$H/$name.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
    [z.write(os.path.join(d, f)) for d, _, fs in os.walk('.') for f in fs]"); rm -rf "$box"
  echo "BRING $H/$name.zip $(sha256sum "$H/$name.zip" | cut -c1-16) $(date +%H:%M:%S)"
  until [ -f "$H/$name.home" ]; do sleep 1; done
  echo "$name is home $(date +%H:%M:%S)"; rm "$H/$name.zip"
}
finish() {  # name: 8 bits, beside the next run; the weights it comes from are at home already
  $P -m large.export "$1" --weights "$R/$1.pt" > "/tmp/export-$1.txt" 2>&1; tail -2 "/tmp/export-$1.txt"
  tar cf "$H/$1-int8.tar" -C "$ASR_WORK/models/own/v3" "$1-int8"; echo "BRING $H/$1-int8.tar $(sha256sum "$H/$1-int8.tar" | cut -c1-16) $(date +%H:%M:%S)"
}

means="$R/$picked/mean.pt"; count=1
for group in "3 5 7" "2 4" "6 8" "1"; do
  for e in $group; do
    $P -m large.train "short-$e" --rate 0.0002 --batch 240 --eighth $e --save-every 99999 $how 2>&1 | grep --line-buffered -v "WARNING:root\|INFO"
    [ -f "$R/short-$e/mean.pt" ] || { echo "short-$e has no weights"; continue; }
    rm -f "$R/short-$e/"part-*.pt "$R/short-$e/last.pt"
    home "short-$e" "$R/short-$e/mean.pt"; means="$means $R/short-$e/mean.pt"; count=$((count + 1))
  done
  names=""
  for share in 1.0 1.25 1.5 0.75 0.5; do
    n="average$count-$share"; names="$names $n"
    $P -m large.hear "$n" choosing --weights $means --share $share --save "$R/$n.pt"; $P -m large.judge choosing "$n" --base start --keep
  done
  best=$($P -m large.judge pick $names | tee /dev/stderr | sed -n 's/^PICKED //p'); echo "AVERAGE OF $count: $best"; date
  for n in $names; do [ "$n" = "$best" ] || rm -f "$R/$n.pt"; done
  [ "$best" = None ] || finish "$best" &
done
wait
home texts "$R/$picked/mean.pt"
echo "SESSION DONE"; date
