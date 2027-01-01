#!/usr/bin/env bash
# Build the cloning reference in the runner's temp directory.
#
#   make_reference.sh <path-or-url> [start_seconds] [seconds]
#
# The reference is public audio: a published episode's preview. The segment is cut to one clear
# stretch of speech, downmixed to mono at 24 kHz, and levelled to -18.9 LUFS, which is the level
# the show's own masters sit at. Nothing here is stored: the file lives in RUNNER_TEMP and the
# job removes it at the end.
set -euo pipefail

src="$1"
start="${2:-0}"
seconds="${3:-12}"
tmp="${RUNNER_TEMP:-/tmp}"

case "$src" in
  http://*|https://*) curl -fsSL "$src" -o "$tmp/ref-source" ;;
  *) cp "$src" "$tmp/ref-source" ;;
esac

echo "source: $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$tmp/ref-source") s"

ffmpeg -v error -y -ss "$start" -t "$seconds" -i "$tmp/ref-source" \
  -ac 1 -ar 24000 -af "loudnorm=I=-18.9:TP=-1.5:LRA=11" "$tmp/ref.wav"

echo "reference: $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$tmp/ref.wav") s at 24 kHz mono"
echo "REF=$tmp/ref.wav" >> "${GITHUB_ENV:-/dev/null}"
