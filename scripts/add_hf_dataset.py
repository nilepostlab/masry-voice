#!/usr/bin/env python3
"""Add an audio dataset from the Hugging Face hub to our pipeline, as its own manifest.

    python scripts/add_hf_dataset.py --dataset Dr-AliGomaa/ar-eg-dataset \
        --speaker gomaa --source aligomaa --licence apache-2.0 \
        --text-column sentence --audio-column audio --out data_legal --max-hours 50

Why a separate manifest: the base corpus stays exactly as it is, and whether a run includes this
material is a flag, not a rewrite. That is what makes "same model, with and without" a real
comparison instead of two differently-shaped datasets.

The audio is decoded here with soundfile rather than through the datasets Audio feature, because that
feature now decodes through torchcodec, which is not installed in the Colab image and fails on the
first row. Reading the bytes and decoding them ourselves removes that dependency.

Long recordings (lectures) are cut into consecutive chunks of --max-clip-seconds, so an hour of
lecture stays an hour of training audio instead of being truncated to its first 30 seconds.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np


def decode(raw: bytes, target_sr: int) -> np.ndarray:
    import soundfile as sf
    import soxr

    audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        audio, sr = soxr.resample(audio, sr, target_sr), target_sr
    return np.ascontiguousarray(audio, dtype="float32")


def chunks(audio: np.ndarray, sr: int, max_seconds: float, min_seconds: float):
    """Consecutive chunks, so a long lecture is not cut down to its opening."""
    size = int(max_seconds * sr)
    for start in range(0, len(audio), size):
        piece = audio[start:start + size]
        if len(piece) >= min_seconds * sr:
            yield piece


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--text-column", default="sentence")
    ap.add_argument("--audio-column", default="audio")
    ap.add_argument("--speaker", required=True, help="voice id written into the manifest")
    ap.add_argument("--source", required=True, help="short source tag, also the manifest file name")
    ap.add_argument("--licence", required=True)
    ap.add_argument("--out", default="data_legal")
    ap.add_argument("--sr", type=int, default=24000)
    ap.add_argument("--max-clip-seconds", type=float, default=30.0)
    ap.add_argument("--min-clip-seconds", type=float, default=3.0)
    ap.add_argument("--max-hours", type=float, default=0.0, help="0 = everything")
    ap.add_argument("--config", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import datasets
    import soundfile as sf

    out = Path(args.out)
    manifest = out / f"manifest_{args.source}.csv"
    if manifest.exists() and not args.force:
        rows = list(csv.DictReader(open(manifest, encoding="utf-8"), delimiter="|"))
        hours = sum(float(r["seconds"]) for r in rows) / 3600
        print(f"{manifest} موجود ({len(rows)} مقطع، {hours:.2f} ساعة) — استخدم --force للبناء من جديد")
        print(json.dumps(dict(clips=len(rows), hours=round(hours, 2), source=args.source), ensure_ascii=False))
        return 0

    kwargs = dict(split=args.split, streaming=True)
    if args.config:
        kwargs["name"] = args.config
    ds = datasets.load_dataset(args.dataset, **kwargs)
    ds = ds.cast_column(args.audio_column, datasets.Audio(decode=False))

    wav_dir = out / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows, seconds_total, clips_in, skipped = [], 0.0, 0, 0
    for i, row in enumerate(ds):
        text = (row.get(args.text_column) or "").strip()
        blob = (row.get(args.audio_column) or {}).get("bytes")
        if not text or not blob:
            skipped += 1
            continue
        try:
            audio = decode(blob, args.sr)
        except Exception:
            skipped += 1
            continue
        clips_in += 1
        for j, piece in enumerate(chunks(audio, args.sr, args.max_clip_seconds, args.min_clip_seconds)):
            name = f"{args.source}-{i:05d}-{j:02d}.wav"
            sf.write(wav_dir / name, piece, args.sr, subtype="PCM_16")
            rows.append(dict(file=str(wav_dir / name), text=text, speaker=args.speaker,
                             seconds=f"{len(piece)/args.sr:.2f}", source=args.source,
                             licence=args.licence, split="train"))
            seconds_total += len(piece) / args.sr
        if i and i % 200 == 0:
            print(f"  {i} rows, {seconds_total/3600:.2f} h", flush=True)
        if args.max_hours and seconds_total >= args.max_hours * 3600:
            break

    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "text", "speaker", "seconds", "source", "licence", "split"],
                           delimiter="|")
        w.writeheader()
        w.writerows(rows)
    report = dict(source=args.source, dataset=args.dataset, licence=args.licence, speaker=args.speaker,
                  clips_in=clips_in, clips=len(rows), skipped=skipped,
                  hours=round(seconds_total / 3600, 2), manifest=str(manifest))
    (out / f"report_{args.source}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
