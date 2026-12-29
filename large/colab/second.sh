# The second session of the large model (docs/design.md, section 36). After every run its weights go home before anything else happens:
# the script waits for the file /content/out/home/<name>.home, which is made by hand when the checksum on the laptop is right.
set -uo pipefail
P="$VENV/bin/python -W ignore"
R="$ASR_WORK/work/v3/runs"; T="$ASR_WORK/work/v3/texts/choosing"; H=/content/out/home
mkdir -p "$H" "$T"

home() {  # name, file with weights, kind: 16 (change since the start in 16 bits, 295 MB) or 8 (in 8 bits for each row, 161 MB)
  name="$1"; box="$H/box-$name"; rm -rf "$box"; mkdir -p "$box"
  if [ "$3" = 16 ]; then $P -m large.keep pack "$2" "$box/$name-change16.pt"; else $P -m large.keep pack8 "$2" "$box/$name-change8.pt"; fi
  cp "$R"/*/log.jsonl "$box/" 2>/dev/null; for r in "$R"/*/; do cp "$r/log.jsonl" "$box/log-$(basename "$r").jsonl" 2>/dev/null; done
  cp "$T"/*.jsonl "$box/" 2>/dev/null; cp -r results/v3/choosing "$box/judged" 2>/dev/null; cp /content/out/second.txt "$box/" 2>/dev/null
  (cd "$box" && python3 -m zipfile -c "$H/$name.zip" ./*); rm -rf "$box"
  echo "BRING $H/$name.zip $(sha256sum "$H/$name.zip" | cut -c1-16) $(date +%H:%M)"
  until [ -f "$H/$name.home" ]; do sleep 2; done
  echo "$name is home $(date +%H:%M)"; rm "$H/$name.zip"
}
run() {  # name, further arguments of the training
  name="$1"; shift
  [ -f "$R/$name/mean.pt" ] || $P -m large.train "$name" --rate 0.0002 --batch 240 --save-every 300 "$@" 2>&1 | grep --line-buffered -v "WARNING:root\|INFO"
  rm -f "$R/$name/state.pt" "$R/$name/"part-*.pt "$R/$name/carry.pt"
}
listen() { name="$1"; shift; $P -m large.hear "$name" choosing "$@"; $P -m large.judge choosing "$name" --base start --keep; }

# 1. Trials, 250 steps on the same sentences: the mixture of noise, then nearness to the start on top of the better one.
declare -A HOW=([trial-first]="" [trial-hard]="--recipe hard")
for t in trial-first trial-hard; do run "$t" --steps 250 ${HOW[$t]}; home "$t" "$R/$t/mean.pt" 8; listen "$t" --weights "$R/$t/mean.pt"; done
better=$($P -m large.judge pick trial-first trial-hard | tee /dev/stderr | sed -n 's/^PICKED //p'); [ "$better" = None ] && better=trial-first
HOW[trial-near]="${HOW[$better]} --near 2"
run trial-near --steps 250 ${HOW[trial-near]}; home trial-near "$R/trial-near/mean.pt" 8; listen trial-near --weights "$R/trial-near/mean.pt"
recipe=$($P -m large.judge pick "$better" trial-near | tee /dev/stderr | sed -n 's/^PICKED //p'); [ "$recipe" = None ] && recipe="$better"
echo "RECIPE $recipe: ${HOW[$recipe]}"; date

# 2. Four short runs from the start, each on another quarter of the speech; their weights are averaged and mixed with the start.
means=""
for q in 1 2 3 4; do run "quarter-$q" --quarter $q ${HOW[$recipe]}; home "quarter-$q" "$R/quarter-$q/mean.pt" 16; means="$means $R/quarter-$q/mean.pt"; done
for share in 1.0 0.75 0.5 0.25; do listen "four-$share" --weights $means --share $share --save "$R/four-$share.pt"; done
four=$($P -m large.judge pick four-1.0 four-0.75 four-0.5 four-0.25 | tee /dev/stderr | sed -n 's/^PICKED //p')
echo "FOUR $four"; date
if [ "$four" != None ]; then
  $P -m large.export "$four" --weights "$R/$four.pt" > /tmp/export.txt 2>&1; tail -2 /tmp/export.txt
  tar cf "$H/$four-int8.tar" -C "$ASR_WORK/models/own/v3" "$four-int8"; echo "BRING $H/$four-int8.tar $(sha256sum "$H/$four-int8.tar" | cut -c1-16)"
  until [ -f "$H/$four-int8.home" ]; do sleep 2; done
  home "$four" "$R/$four.pt" 16
fi

# 3. If the card is still there: the same recipe in one long pass, to see whether averaging short runs is really better.
run long ${HOW[$recipe]}; home long "$R/long/mean.pt" 16
for share in 1.0 0.75 0.5 0.25; do listen "long-$share" --weights "$R/long/mean.pt" --share $share --save "$R/long-$share.pt"; done
long=$($P -m large.judge pick long-1.0 long-0.75 long-0.5 long-0.25 | tee /dev/stderr | sed -n 's/^PICKED //p')
if [ "$four" = None ]; then final="$long"; elif [ "$long" = None ]; then final="$four"; else final=$($P -m large.judge pick "$four" "$long" | tee /dev/stderr | sed -n 's/^PICKED //p'); fi
echo "LONG $long FINAL $final"; date
if [ "$final" = "$long" ] && [ "$long" != None ]; then
  $P -m large.export "$long" --weights "$R/$long.pt" > /tmp/export.txt 2>&1
  tar cf "$H/$long-int8.tar" -C "$ASR_WORK/models/own/v3" "$long-int8"; echo "BRING $H/$long-int8.tar $(sha256sum "$H/$long-int8.tar" | cut -c1-16)"
  until [ -f "$H/$long-int8.home" ]; do sleep 2; done
fi
home texts "$R/long/mean.pt" 8
echo "SESSION DONE"; date
