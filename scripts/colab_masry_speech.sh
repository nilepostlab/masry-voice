#!/usr/bin/env bash
# One block for the first half hour of a Colab GPU slot: render the 20 scorecard sentences with
# Masry-Speech, then score them. Run it from the repo root on a T4.
#
#   export HF_TOKEN=hf_...        # a read token from the account that accepted the model gate
#   bash scripts/colab_masry_speech.sh
#
# It prints the scorecard line and leaves out/masry-speech/*.wav plus out/scorecard-masry.json.
set -euo pipefail

python -m pip install -q --upgrade pip
python -m pip install -q torch "voxcpm==2.0.3" soundfile safetensors huggingface_hub faster-whisper librosa

if [ -z "${HF_TOKEN:-}" ]; then
  echo "!! HF_TOKEN مش متسجّل. الموديل gated، فمن غيره التحميل هيفشل بـ401." >&2
  exit 2
fi

mkdir -p out/masry-speech
python scripts/run_masry_speech.py --out out/masry-speech --token "$HF_TOKEN" 2>&1 | tee out/masry-speech/render.log

echo "== مقاطع: $(ls out/masry-speech/*.wav 2>/dev/null | wc -l) من 20"
python scripts/scorecard.py \
  --manifest examples/scorecard-sentences.tsv \
  --ours out/masry-speech \
  --label-ours "Masry-Speech" \
  --asr medium \
  --bar scripts/scorecard-bar.json \
  --out out/scorecard-masry.json 2>&1 | tee out/masry-speech/score.log

echo
echo "== ملفات جاهزة للسمع:"
ls -la out/masry-speech/*.wav | head -5
echo "== الجدول: out/scorecard-masry.json"
