#!/usr/bin/env python3
"""Chatterbox, cloned from a reference clip, measured on the machine that rendered it.

    python scripts/chatterbox_clone.py sample --ref ref.wav --out out
    python scripts/chatterbox_clone.py long   --ref ref.wav --out out --minutes 74

Two modes, because they answer two different questions. `sample` is the ear test: it renders the
comparison clip, including the words edge-tts got wrong («قطر», «اتولدت»), so the answer is about
the thing the show complained about. `long` renders an episode-sized text and reports the wall
clock it actually took, because a realtime factor guessed from a 30-second clip has been wrong
before.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np

SR = 24000
REPO = "oddadmix/lahgtna-chatterbox-v1"

# The comparison clip: the probe's narration plus the two words edge-tts mispronounced.
CLIP = (
    "الحكاية بدأت في قرية صغيرة على طرف الدلتا، سنة ألف وتسعمية وواحد وتلاتين. "
    "اتولدت في القاهرة، وما شفتش الدلتا في حياتي غير من شباك القطر. "
    "الشيخ قال للناس: اللي يسمع خبط تحت الأرض بالليل، ما يفتحش. "
    "وفي الليلة التالتة، سمعوا الخبط."
)
EXAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples",
                       "ep01_after_midnight.txt")


def narration(chars: int) -> str:
    lines = []
    with open(EXAMPLE, encoding="utf-8") as fh:
        for line in fh:
            bare = line.strip()
            if bare and not bare.startswith("#") and not bare.startswith("["):
                lines.append(bare)
    base = " ".join(lines)
    out = base
    while len(out) < chars:
        out += " " + base
    return out[:chars].rsplit(" ", 1)[0] + "."


def sentences(text: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.!؟?])\s+", text.strip()) if s.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sample", "long", "shard"])
    ap.add_argument("--ref", required=True, help="reference clip for the clone (wav, 6-20 s)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--minutes", type=int, default=74)
    ap.add_argument("--chars", type=int, default=0, help="sample mode: override the clip length")
    ap.add_argument("--shard-file", default="", help="shard mode: one shard of an episode script")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.mode == "shard":
        if not args.shard_file:
            raise SystemExit("shard mode needs --shard-file")
        text = open(args.shard_file, encoding="utf-8").read()
        name = os.path.splitext(os.path.basename(args.shard_file))[0]   # shard-07
    elif args.mode == "sample":
        text = CLIP
    else:
        text = narration(int(args.minutes * 60 * 10.4))
    if args.chars:
        text = text[: args.chars]

    started = time.time()
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    from huggingface_hub import snapshot_download

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = snapshot_download(args.repo)
    model = ChatterboxMultilingualTTS.from_local(ckpt, device)
    load_seconds = round(time.time() - started, 1)
    print(f"loaded {args.repo} on {device} in {load_seconds} s", flush=True)

    pieces, per_sentence = [], []
    render_started = time.time()
    for i, part in enumerate(sentences(text)):
        t = time.time()
        wav = model.generate(text=part, language_id="ar", audio_prompt_path=args.ref,
                             exaggeration=0.5, temperature=0.8, cfg_weight=0.5)
        audio = wav.squeeze(0).detach().cpu().numpy().astype(np.float32)
        sr = int(getattr(model, "sr", SR))
        if sr != SR:
            n = int(round(len(audio) * SR / sr))
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
        pieces.append(audio.astype(np.float32))
        pieces.append(np.zeros(int(SR * 0.35), dtype=np.float32))
        per_sentence.append({"sentence": i, "chars": len(part),
                             "seconds": round(len(audio) / SR, 2),
                             "wall_seconds": round(time.time() - t, 1)})
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(sentences(text))}", flush=True)
    render_wall = round(time.time() - render_started, 1)

    audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    import soundfile as sf
    stem = name if args.mode == "shard" else "chatterbox"
    wav_path = os.path.join(args.out, f"{stem}.wav")
    sf.write(wav_path, audio, SR, subtype="PCM_16")
    try:
        sf.write(os.path.join(args.out, f"{stem}.mp3"), audio, SR, format="MP3")
    except Exception:
        pass

    seconds = len(audio) / SR
    result = {
        "mode": args.mode, "repo": args.repo, "device": device, "reference": os.path.basename(args.ref),
        "chars": len(text), "sentences": len(per_sentence),
        "audio_seconds": round(seconds, 1), "audio_minutes": round(seconds / 60, 2),
        "load_seconds": load_seconds, "render_wall_seconds": render_wall,
        "realtime_factor": round(render_wall / seconds, 3) if seconds else None,
        "chars_per_second": round(len(text) / seconds, 2) if seconds else None,
        "per_sentence": per_sentence,
    }
    with open(os.path.join(args.out, f"{stem}.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k != "per_sentence"}, indent=1,
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
