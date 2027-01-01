#!/usr/bin/env python3
"""The same six words through SILMA TTS, the other Apache-2.0 candidate.

    python scripts/silma_bench.py --ref ref.wav --out out

SILMA is 150M parameters, Apache-2.0, and clones from a short reference; its own page promises
Fusha/MSA fluency and full diacritization support, which is both the promise and the risk for an
Egyptian show. So it is run against the same six words, plain and pointed, and measured the same
way as the others: peak, clipping, high-frequency energy, level.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pron_bench import WORDS, analyse, polish  # noqa: E402

SR = 24000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import soundfile as sf
    from silma_tts.api import SilmaTTS

    tts = SilmaTTS()
    ref_audio, sr = sf.read(args.ref, dtype="float32")
    if ref_audio.ndim > 1:
        ref_audio = ref_audio.mean(axis=1)
    if sr != SR:
        n = int(round(len(ref_audio) * SR / sr))
        ref_audio = np.interp(np.linspace(0, len(ref_audio) - 1, n), np.arange(len(ref_audio)), ref_audio)
    ref_path = os.path.join(args.out, "silma_ref.wav")
    sf.write(ref_path, ref_audio.astype(np.float32), SR, subtype="PCM_16")

    summary = {"model": "silma-tts", "words": [w[0] for w in WORDS], "variants": {}}
    gap = np.zeros(int(SR * 0.45), dtype=np.float32)

    for name, pointed in (("silma_plain", False), ("silma_diac", True)):
        pieces, items = [], []
        for i, (plain, diac, carrier_plain, carrier_diac) in enumerate(WORDS):
            for kind, text in (("word", diac if pointed else plain),
                               ("sentence", carrier_diac if pointed else carrier_plain)):
                wav, sr_out, _ = tts.infer(ref_file=ref_path, ref_text=None, gen_text=text)
                audio = np.asarray(wav, dtype=np.float32).reshape(-1)
                if sr_out != SR:
                    n = int(round(len(audio) * SR / sr_out))
                    audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
                items.append({"word": plain, "kind": kind, "text": text,
                              "raw": analyse(audio), "polished": analyse(polish(audio))})
                pieces.extend([polish(audio), gap])
                print(f"  {name} {i+1}/{len(WORDS)} {kind} {plain}", flush=True)
        audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        sf.write(os.path.join(args.out, f"{name}.wav"), audio, SR, subtype="PCM_16")
        sf.write(os.path.join(args.out, f"{name}.mp3"), audio, SR, format="MP3")
        summary["variants"][name] = {"seconds": round(len(audio) / SR, 1), "items": items}

    with open(os.path.join(args.out, "silma_bench.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: v["seconds"] for k, v in summary["variants"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
