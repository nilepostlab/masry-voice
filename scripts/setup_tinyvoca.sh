#!/usr/bin/env bash
# Build the forked espeak-ng that tiny-voca's Egyptian phonemiser needs, and fetch the model.
# Ubuntu/Debian:  sudo apt install -y cmake build-essential ffmpeg
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${HERE}/build/espeak-arz"

# Pinned on purpose. This script downloads a tarball and compiles C out of it, so "the newest
# revision of the Hub repo" is not good enough: the same command would build different code next
# week. Bumping this is a decision someone makes and reads the diff for, not something that
# happens because a repo moved.
REV="608ae27657690b44f18559a44f68b743e7c5604e"

python3 -m pip install --quiet "torch" --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --quiet huggingface_hub soundfile numpy

echo "==> fetching the tiny-voca Egyptian checkpoint (5.7M params, Apache-2.0)"
python3 - "$REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
rev = sys.argv[1]
p = snapshot_download("oddadmix/tiny-voca-neural-egyptian-code-switching", revision=rev)
if not p.rstrip("/").endswith(rev):
    raise SystemExit(f"the checkpoint landed in {p}, not the pinned revision {rev} — refusing to build")
print(p)
PY

echo "==> building the forked espeak-ng (Cairene stress rules)"
MODEL_DIR="$(python3 -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download("oddadmix/tiny-voca-neural-egyptian-code-switching", revision=sys.argv[1]))' "$REV")"
mkdir -p "${HERE}/build" && rm -rf "${HERE}/build/src" "${BUILD}"
mkdir -p "${HERE}/build/src"
tar -xzf "${MODEL_DIR}/espeak-ng-arz.tar.gz" -C "${HERE}/build/src"
mkdir -p "${BUILD}"
cmake -S "${HERE}/build/src" -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "${BUILD}" -j"$(nproc)" >/dev/null

echo "==> done. export ARZ_ESPEAK_ROOT=${BUILD}"
