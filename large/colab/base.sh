# The publisher's base file becomes the start (docs/design.md, section 33, point 11). Then the same check as for the training state.
set -euo pipefail
P="$VENV/bin/python -W ignore"
file="$ASR_WORK/models/xasr/base-pretrained.pt"
name="Gilgamesh-J/X-ASR/838297cd47fed858e6cf72eaf5a52f948a3edd73/X-ASR-zh-en/zipformer/checkpoint/pretrained.pt"
[ -f "$file" ] || curl -sSfL --retry 8 -o "$file" "https://media.githubusercontent.com/media/$name"
echo "f5164fa16f2b11f7ceb8b3912557aca8e22c98157c59378242aedb0d46c2d136  $file" | sha256sum -c
$P -m large.public base "$file"
rm "$file"
bash large/colab/listen_start.sh
