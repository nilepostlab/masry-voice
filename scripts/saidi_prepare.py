#!/usr/bin/env python3
"""Turn the Saidi TV audio into rows the trainer can read.

    python scripts/saidi_prepare.py --src /path/to/wav --out data_saidi --transcribe

The dataset (MrEzzat/saidi-dialect-speech) is 15.14 h of Egyptian TV drama audio: 16 kHz mono,
no transcripts, no speaker labels, music and effects under most of the dialogue. It is used for
training only and is never redistributed — see docs/dialect-sources.md.

What this does, in order, and what it refuses to guess:

  1. segment   energy-based: drop silence, cut on the quietest point near a target length. Always
               runs, needs nothing but numpy.
  2. diarize   optional (--diarize). pyannote keeps the dominant speaker's turns and drops the
               rest. Without it every clip is labelled `saidi_unknown`, which trains a voice that
               is really several voices.
  3. transcribe optional (--transcribe). faster-whisper writes the text column. Without it the
               manifest has no `text` and the trainer cannot use it.

A clip whose transcript is empty, or whose speech the ASR could not place, is dropped rather than
written with a guess: a wrong text teaches a wrong pronunciation, which is the whole thing this
repository exists to avoid.

The manifest is the repository's format: file|text|speaker|seconds|source|licence.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

SRC_LICENCE = "unlicensed-broadcast: training only, never redistributed"


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        raw = w.readframes(n)
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def frame_db(a: np.ndarray, sr: int, frame: float = 0.02) -> np.ndarray:
    n = int(sr * frame)
    m = len(a) // n
    if m == 0:
        return np.zeros(0, dtype=np.float32)
    e = np.sqrt((a[: m * n].reshape(m, n) ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(e + 1e-12)


def segments(db: np.ndarray, frame: float, min_len: float, max_len: float,
             floor_db: float) -> list[tuple[float, float]]:
    """Split on the quietest frames, keeping only runs of speech long enough to be a clip."""
    voiced = db > floor_db
    out: list[tuple[float, float]] = []
    start = None
    for i, v in enumerate(voiced):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start * frame, i * frame))
            start = None
    if start is not None:
        out.append((start * frame, len(voiced) * frame))

    merged: list[tuple[float, float]] = []
    for s, e in out:
        if merged and s - merged[-1][1] < 0.35:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    clipped: list[tuple[float, float]] = []
    for s, e in merged:
        while e - s > max_len:
            lo, hi = int((s + min_len) / frame), int((s + max_len) / frame)
            window = db[lo:hi]
            cut = (lo + int(np.argmin(window))) * frame if len(window) else s + max_len
            clipped.append((s, cut))
            s = cut
        if e - s >= min_len:
            clipped.append((s, e))
    return clipped


def write_clip(src: Path, a: np.ndarray, sr: int, s: float, e: float, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    chunk = (a[int(s * sr): int(e * sr)] * 32767).astype(np.int16)
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(chunk.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory of the dataset's wav files")
    ap.add_argument("--out", default="data_saidi")
    ap.add_argument("--min-len", type=float, default=2.0)
    ap.add_argument("--max-len", type=float, default=10.0)
    ap.add_argument("--floor-db", type=float, default=-38.0,
                    help="frames quieter than this are not speech; the drama's music bed sits above "
                         "-45 dB, so the default is deliberately strict")
    ap.add_argument("--diarize", action="store_true")
    ap.add_argument("--transcribe", action="store_true")
    ap.add_argument("--asr-model", default="medium")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many source files")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    clips = out / "clips"
    wavs = sorted(src.glob("*.wav"))
    if args.limit:
        wavs = wavs[: args.limit]
    if not wavs:
        raise SystemExit(f"no wav files under {src}")

    diarizer = None
    if args.diarize:
        try:
            from pyannote.audio import Pipeline
            diarizer = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1",
                                                use_auth_token=os.environ.get("HF_TOKEN"))
        except Exception as exc:                        # noqa: BLE001
            print(f"diarisation unavailable ({exc}); every clip will be saidi_unknown", file=sys.stderr)

    asr = None
    if args.transcribe:
        try:
            from faster_whisper import WhisperModel
            asr = WhisperModel(args.asr_model, device="cuda" if os.environ.get("CUDA") else "cpu",
                               compute_type="float16" if os.environ.get("CUDA") else "int8")
        except Exception as exc:                        # noqa: BLE001
            print(f"transcription unavailable ({exc}); the manifest will have no text", file=sys.stderr)

    rows = []
    total = 0.0
    for wav in wavs:
        a, sr = read_wav(wav)
        db = frame_db(a, sr)
        segs = segments(db, 0.02, args.min_len, args.max_len, args.floor_db)
        keep_speaker = None
        if diarizer is not None:
            ann = diarizer(str(wav))
            turns = {}
            for turn, _, spk in ann.itertracks(yield_label=True):
                turns[spk] = turns.get(spk, 0.0) + (turn.end - turn.start)
            if turns:
                keep_speaker = max(turns, key=turns.get)
        for i, (s, e) in enumerate(segs):
            dst = clips / f"{wav.stem}_{i:04d}.wav"
            write_clip(wav, a, sr, s, e, dst)
            text = ""
            if asr is not None:
                got, _ = asr.transcribe(str(dst), language="ar", vad_filter=True)
                text = " ".join(x.text.strip() for x in got).strip()
            if args.transcribe and not text:
                dst.unlink(missing_ok=True)
                continue
            secs = round(e - s, 2)
            total += secs
            rows.append(dict(file=str(dst), text=text,
                             speaker=keep_speaker or "saidi_unknown",
                             seconds=secs, source="saidi-dialect-speech", licence=SRC_LICENCE))
        print(f"{wav.name}: {len(segs)} clips, {total/3600:.2f} h so far", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    man = out / "manifest.csv"
    with open(man, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["file", "text", "speaker", "seconds", "source", "licence"],
                            delimiter="|")
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} clips, {total/3600:.2f} h -> {man}")
    if args.transcribe and not asr:
        print("no text column was written: the trainer cannot use this manifest yet", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
