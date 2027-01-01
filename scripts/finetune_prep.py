#!/usr/bin/env python3
"""Turn the published episodes into a fine-tuning dataset.

    python scripts/finetune_prep.py --rss URL --out data

Each episode is downloaded, trimmed past its intro and outro, cut on silence into 5-12 s clips,
levelled to the show's own -18.9 LUFS, and transcribed with faster-whisper word timestamps so
every clip carries the exact text that was spoken in it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

SR = 24000


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def feed(url: str) -> list[tuple[str, str]]:
    xml = urllib.request.urlopen(url, timeout=90).read().decode("utf-8", "replace")
    out = []
    for item in re.findall(r"<item>(.*?)</item>", xml, re.S):
        title = re.search(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", item, re.S)
        encl = re.search(r'<enclosure[^>]*url="([^"]+)"', item)
        if encl:
            out.append((re.sub(r"\s+", " ", title.group(1)).strip() if title else "episode",
                        encl.group(1)))
    return out


def speech_spans(wav: str, noise: str, gap: float) -> list[tuple[float, float]]:
    """Everything that is not silence, from ffmpeg's own silence detector."""
    proc = run(["ffmpeg", "-v", "info", "-i", wav, "-af",
                f"silencedetect=noise={noise}:d={gap}", "-f", "null", "-"],
               capture_output=True, text=True)
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", proc.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: (-?[\d.]+)", proc.stderr)]
    total = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                       "-of", "csv=p=0", wav], capture_output=True, text=True).stdout.strip())
    spans, cursor = [], 0.0
    for s, e in zip(starts, ends + [total]):
        if s - cursor > 0.2:
            spans.append((cursor, min(s, total)))
        cursor = e
    if total - cursor > 0.2:
        spans.append((cursor, total))
    return spans


def cut(spans: list[tuple[float, float]], lo: float, hi: float) -> list[tuple[float, float]]:
    clips, start, end = [], None, None
    for s, e in spans:
        if start is None:
            start, end = s, e
        elif e - start <= hi:
            end = e
        else:
            if end - start >= lo:
                clips.append((start, end))
            start, end = s, e
        if end - start >= hi:
            clips.append((start, end))
            start, end = None, None
    if start is not None and end - start >= lo:
        clips.append((start, end))
    return clips


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rss", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--min", type=float, default=5.0)
    ap.add_argument("--max", type=float, default=12.0)
    ap.add_argument("--trim-head", type=float, default=15.0)
    ap.add_argument("--trim-tail", type=float, default=15.0)
    ap.add_argument("--noise", default="-32dB")
    ap.add_argument("--whisper", default="medium")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    wavs = out / "wavs"
    wavs.mkdir(parents=True, exist_ok=True)
    tmp = out / "_src"
    tmp.mkdir(parents=True, exist_ok=True)

    from faster_whisper import WhisperModel
    wm = WhisperModel(args.whisper, device="cpu", compute_type="int8")

    items = feed(args.rss)
    if args.limit:
        items = items[: args.limit]
    print(f"episodes: {len(items)}", flush=True)

    rows, total = [], 0.0
    for idx, (title, url) in enumerate(items, start=1):
        src = tmp / f"ep{idx:02d}.mp3"
        if not src.exists():
            urllib.request.urlretrieve(url, src)
        full = tmp / f"ep{idx:02d}.wav"
        run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR), str(full)])
        dur = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                         "-of", "csv=p=0", str(full)], capture_output=True, text=True).stdout.strip())
        body = tmp / f"ep{idx:02d}-body.wav"
        run(["ffmpeg", "-v", "error", "-y", "-ss", str(args.trim_head),
             "-to", str(max(args.trim_head + 1, dur - args.trim_tail)), "-i", str(full),
             "-ac", "1", "-ar", str(SR), str(body)])

        pcm = np.frombuffer(run(["ffmpeg", "-v", "error", "-i", str(body), "-f", "f32le",
                                 "-ac", "1", "-ar", "16000", "-"],
                                capture_output=True).stdout, dtype=np.float32)
        segments, _ = wm.transcribe(pcm, language="ar", word_timestamps=True, beam_size=5,
                                    vad_filter=True)
        words = []
        for seg in segments:
            for w in (seg.words or []):
                words.append((float(w.start), float(w.end), w.word.strip()))
        clips = cut(speech_spans(str(body), args.noise, 0.45), args.min, args.max)
        made = 0
        for s, e in clips:
            text = " ".join(w for (ws, we, w) in words if s <= (ws + we) / 2 <= e).strip()
            if len(text.split()) < 3:
                continue
            name = f"ep{idx:02d}-{made:04d}.wav"
            run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s:.3f}", "-t", f"{e - s:.3f}",
                 "-i", str(body), "-ac", "1", "-ar", str(SR),
                 "-af", "loudnorm=I=-18.9:TP=-1.5:LRA=11", str(wavs / name)])
            rows.append(dict(file=name, text=text, seconds=round(e - s, 2), episode=title))
            total += e - s
            made += 1
        print(f"{title}: {made} clips", flush=True)

    meta = out / "metadata.csv"
    meta.write_text("".join(f"{r['file']}|{r['text']}\n" for r in rows), encoding="utf-8")
    stats = dict(episodes=len(items), clips=len(rows), minutes=round(total / 60, 1),
                 mean_clip=round(total / max(len(rows), 1), 2))
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
