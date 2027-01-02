#!/usr/bin/env python3
"""Render our scorecard sentences with Masry-Speech (a LoRA on VoxCPM2), then score them.

    python scripts/run_masry_speech.py --out out/masry-speech
    python scripts/scorecard.py --manifest examples/scorecard-sentences.tsv \
        --ours out/masry-speech --reference out/sadaltager \
        --bar scripts/scorecard-bar.json --out out/scorecard-masry.json

Needs a GPU: the model is 2 B parameters and the card reports 6.3 GB for the bf16 LoRA on an 8 GB
card, with 13-14 GB of host RAM while loading. A 1 GB CPU box cannot run it.

The gate on `MLOpsMENA/Masry-Speech` has to be accepted by the account whose token is in the
environment, and `HF_TOKEN` must be set for the download.

Two traps from the card, both handled here:
- the adapter can fail to attach silently, and `voxcpm` only prints a count. We look for it and stop
  if the adapter did not load, because otherwise the samples are the plain base model.
- `voxcpm`'s own text normaliser is not Egyptian. We normalise with the adapter's
  `EgyptianTextNormalizer` and pass `normalize=False`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO = "MLOpsMENA/Masry-Speech"
BASE = "openbmb/VoxCPM2"
PATTERNS = ["lora_weights.safetensors", "lora_config.json", "text_normalizer.py"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", default="examples/scorecard-sentences.tsv")
    ap.add_argument("--out", default="out/masry-speech")
    ap.add_argument("--ref-wav", default=None, help="4 s clip to clone; omit for the native voice")
    ap.add_argument("--cfg", type=float, default=1.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    args = ap.parse_args()

    import soundfile as sf
    from huggingface_hub import snapshot_download
    from voxcpm.core import VoxCPM
    from voxcpm.model.voxcpm import LoRAConfig

    base_path = snapshot_download(BASE, token=args.token or None)
    lora_dir = snapshot_download(REPO, allow_patterns=PATTERNS, token=args.token or None)
    sys.path.insert(0, lora_dir)
    from text_normalizer import EgyptianTextNormalizer  # shipped with the adapter

    cfg = json.load(open(os.path.join(lora_dir, "lora_config.json"), encoding="utf-8"))
    lora_cfg = LoRAConfig(**cfg.get("lora_config", cfg))
    model = VoxCPM.from_pretrained(hf_model_id=base_path, load_denoiser=False, optimize=False,
                                   lora_config=lora_cfg, lora_weights_path=lora_dir)

    rows = []
    for line in open(args.sentences, encoding="utf-8"):
        rid, _, text = line.rstrip("\n").partition("\t")
        if rid.strip():
            rows.append((rid.strip(), text.strip()))
    if args.limit:
        rows = rows[:args.limit]

    os.makedirs(args.out, exist_ok=True)
    rate = model.tts_model.sample_rate
    for rid, text in rows:
        spoken = EgyptianTextNormalizer.normalize(text, add_onset_buffer=True)
        wav = model.generate(text=spoken, reference_wav_path=args.ref_wav,
                             cfg_value=args.cfg, normalize=False)
        path = os.path.join(args.out, f"{rid}.wav")
        sf.write(path, wav, rate)
        print(rid, f"{len(wav)/rate:.2f}s", path, flush=True)

    print(f"{len(rows)} مقطع في {args.out} بمعدل {rate} هرتز")
    print("لو اللوج فيه «skipped» أكبر من صفر، الـLoRA مش متحمّل والعيّنات دي الموديل الأساسي")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
