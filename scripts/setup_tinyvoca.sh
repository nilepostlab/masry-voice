#!/usr/bin/env bash
# Build the forked espeak-ng that tiny-voca's Egyptian phonemiser needs, and fetch the model.
# Ubuntu/Debian:  sudo apt install -y cmake build-essential ffmpeg
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${HERE}/build/espeak-arz"

python3 -m pip install --quiet "torch" --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --quiet huggingface_hub soundfile numpy

echo "==> fetching the tiny-voca Egyptian checkpoint (5.7M params, Apache-2.0)"
python3 - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("oddadmix/tiny-voca-neural-egyptian-code-switching")
print(p)
PY

echo "==> building the forked espeak-ng (Cairene stress rules)"
MODEL_DIR="$(python3 -c 'from huggingface_hub import snapshot_download;print(snapshot_download("oddadmix/tiny-voca-neural-egyptian-code-switching"))')"
mkdir -p "${HERE}/build" && rm -rf "${HERE}/build/src" "${BUILD}"
mkdir -p "${HERE}/build/src"
tar -xzf "${MODEL_DIR}/espeak-ng-arz.tar.gz" -C "${HERE}/build/src"
mkdir -p "${BUILD}"
cmake -S "${HERE}/build/src" -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "${BUILD}" -j"$(nproc)" >/dev/null

echo "==> done. export ARZ_ESPEAK_ROOT=${BUILD}"
