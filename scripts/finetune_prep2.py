#!/usr/bin/env python3
"""Build a word-aligned single-speaker dataset for F5-TTS from the published episodes.

    python scripts/finetune_prep2.py --rss URL --out data2

The first prep cut the audio on silence spans and then picked up whatever words fell inside
the cut, so a clip's text could run across a whole story while its audio was twelve seconds.
Here the words come first: whisper returns word timestamps, the words are grouped into clips,
and the audio is cut exactly where the group starts and ends. Text and audio are the same span
by construction, and a words-per-second check flags anything that still looks wrong.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

SR = 24000


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def feed(url: str) -> list[tuple[str, str]]:
    xml = urllib.request.urlopen(url, timeout=120).read().decode("utf-8", "replace")
    out = []
    for item in re.findall(r"<item>(.*?)</item>", xml, re.S):
        title = re.search(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", item, re.S)
        encl = re.search(r'<enclosure[^>]*url="([^"]+)"', item)
        if encl:
            out.append((re.sub(r"\s+", " ", title.group(1)).strip() if title else "episode",
                        encl.group(1)))
    return out


def group(words, min_s, max_s, gap):
    """Consecutive words into clips: break on a pause once long enough, or at the hard cap."""
    clips, cur = [], []
    for w in words:
        if not cur:
            cur = [w]
            continue
        start, end = cur[0][0], w[1]
        long_enough = cur[-1][1] - cur[0][0] >= min_s
        if end - start > max_s or (long_enough and w[0] - cur[-1][1] > gap):
            clips.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        clips.append(cur)
    merged = []
    for c in clips:                                  # a short tail joins its neighbour
        if merged and c[-1][1] - c[0][0] < min_s and c[-1][1] - merged[-1][0][0] <= max_s:
            merged[-1].extend(c)
        else:
            merged.append(c)
    return merged


def clean(text: str) -> str:
    text = re.sub(r"[\u266a\u266b♪♫]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rss", required=True)
    ap.add_argument("--out", default="data2")
    ap.add_argument("--min", type=float, default=4.0)
    ap.add_argument("--max", type=float, default=10.0)
    ap.add_argument("--gap", type=float, default=0.35)
    ap.add_argument("--trim-head", type=float, default=12.0)
    ap.add_argument("--trim-tail", type=float, default=18.0)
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

    rows, qa, total = [], [], 0.0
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
                                    vad_filter=True, condition_on_previous_text=False)
        words = []
        for seg in segments:
            for w in (seg.words or []):
                tok = clean(w.word)
                if tok:
                    words.append((float(w.start), float(w.end), tok))
        print(f"ep{idx:02d}: {len(words)} words", flush=True)

        made = 0
        for clip in group(words, args.min, args.max, args.gap):
            s = max(0.0, clip[0][0] - 0.08)
            e = clip[-1][1] + 0.10
            text = clean(" ".join(w for (_, _, w) in clip))
            if len(text.split()) < 3 or e - s < 2.5:
                continue
            name = f"ep{idx:02d}-{made:04d}.wav"
            run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s:.3f}", "-t", f"{e - s:.3f}",
                 "-i", str(body), "-ac", "1", "-ar", str(SR),
                 "-af", "loudnorm=I=-18.9:TP=-1.5:LRA=11", str(wavs / name)])
            n = len(text.split())
            rows.append((str((wavs / name).resolve()), text, round(e - s, 2), title))
            qa.append(dict(file=name, seconds=round(e - s, 2), words=n,
                           wps=round(n / max(e - s, 0.01), 2)))
            total += e - s
            made += 1
        print(f"{title}: {made} clips", flush=True)

    meta = out / "metadata.csv"
    meta.write_text("audio_file|text\n" + "".join(f"{p}|{t}\n" for p, t, _, _ in rows),
                    encoding="utf-8")
    wps = [q["wps"] for q in qa]
    odd = [q for q in qa if q["wps"] < 1.5 or q["wps"] > 6.0]
    stats = dict(episodes=len(items), clips=len(rows), minutes=round(total / 60, 1),
                 mean_clip=round(total / max(len(rows), 1), 2),
                 mean_words_per_sec=round(sum(wps) / max(len(wps), 1), 2),
                 clips_flagged=len(odd))
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "qa.json").write_text(json.dumps(odd, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
