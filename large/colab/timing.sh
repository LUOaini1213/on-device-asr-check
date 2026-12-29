# Seconds of sound for each second, and memory, for several sizes of a batch. Nothing is saved. Set ASR_WORK to the folder of the small set.
P="$VENV/bin/python -W ignore"
for seconds in ${@:-60 120 200 280 360}; do
  echo "== batch of $seconds s"
  $P -m large.train timing --rate 0.0001 --batch $seconds --steps 21 --no-save 2>&1 | grep -E "'step'|left out|Error" | cut -c1-330 | tail -4
done
