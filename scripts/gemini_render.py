#!/usr/bin/env python3
"""Render a whole episode through the Gemini TTS API in one job.

    GEMINI_API_KEY=... python scripts/gemini_render.py ep01.txt -o out/ep01.wav \
        --voice Sadaltager --chunk-chars 3000

Splits on paragraph breaks, packs paragraphs into chunks of at most
--chunk-chars, synthesizes each chunk, joins them with 150 ms of silence, and
writes the wav, an mp3 at the show's delivery settings (mono 32 kbps), a
manifest of every chunk, and a timing file.

The API's own limits are per request, not per episode, so a 34 500-character
episode goes out as a dozen calls in one job. A 429 backs off and retries
rather than failing the run: the quota is per minute, and a job that dies on
minute one of a 40-minute render wastes the whole run.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np

SR = 24000
GAP_S = 0.150


def _fits(text: str, chars: int, octets: int) -> bool:
    """Arabic costs two UTF-8 bytes a character, so a limit in characters is not
    a limit in bytes. Enforce both."""
    return len(text) <= chars and len(text.encode("utf-8")) <= octets


def narration_only(text: str) -> str:
    """Drop cue and comment lines: `[amb: ...]` and `#speaker: ...` are instructions, not words.

    A script written for this pipeline carries its sound design in the text. Handed to an API
    that reads the transcript verbatim, a cue line is read out loud, so it never reaches the
    API in the first place.
    """
    keep = []
    for line in text.splitlines():
        bare = line.strip()
        if not bare or bare.startswith("[") or bare.startswith("#"):
            continue
        keep.append(bare)
    return "\n\n".join(keep)


def chunks(text: str, limit: int, byte_limit: int = 4000) -> list[str]:
    """Paragraph, then sentence, then word boundaries, in that order.

    The order matters for speech: a chunk that starts mid-sentence makes the
    model start a new utterance, and the seam is audible.
    """
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) == 1:  # a script written as one long block
        paras = [s.strip() for s in re.split(r"(?<=[.!؟?])\s+", text) if s.strip()]
    out, buf = [], ""
    for p in paras:
        candidate = f"{buf} {p}".strip() if buf else p
        if buf and not _fits(candidate, limit, byte_limit):
            out.append(buf.strip())
            buf = p
        else:
            buf = candidate
        while not _fits(buf, limit, byte_limit):
            # too long even alone: cut on a space, never inside a word, and never past the
            # byte limit either (3000 Arabic characters are 6000 bytes, not 3000)
            cut = buf.rfind(" ", 0, limit)
            if cut <= limit // 3:
                cut = min(limit, len(buf))
            while cut > 1 and len(buf[:cut].encode("utf-8")) > byte_limit:
                cut = int(cut * byte_limit / len(buf[:cut].encode("utf-8"))) or 1
            piece, buf = buf[:cut].strip(), buf[cut:].strip()
            if piece:
                out.append(piece)
    if buf.strip():
        out.append(buf.strip())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("-o", "--out", default="out/episode.wav")
    ap.add_argument("--voice", default="Sadaltager")
    ap.add_argument("--model", default="gemini-3.8-flash-tts")
    ap.add_argument("--style", default="")
    ap.add_argument("--chunk-chars", type=int, default=3000)
    ap.add_argument("--chunk-bytes", type=int, default=4000,
                    help="UTF-8 bytes per call; Arabic is 2 bytes a character")
    ap.add_argument("--mp3-bitrate", default="32k")
    ap.add_argument("--max-chars", type=int, default=0, help="0 = the whole script")
    args = ap.parse_args()

    text = narration_only(pathlib.Path(args.script).read_text(encoding="utf-8"))
    if args.max_chars:
        text = text[: args.max_chars]
    if not text:
        raise SystemExit(f"{args.script} is empty")

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
    from masry_voice.engines_gemini import Gemini

    engine = Gemini(model=args.model, style=args.style or None)
    parts = chunks(text, args.chunk_chars, args.chunk_bytes)
    print(f"{len(text)} chars -> {len(parts)} chunks "
          f"(max {max(len(p) for p in parts)} chars / "
          f"{max(len(p.encode('utf-8')) for p in parts)} bytes)", flush=True)

    gap = np.zeros(int(SR * GAP_S), dtype=np.float32)
    pieces, manifest = [], []
    t_all = time.time()
    for i, part in enumerate(parts, 1):
        t = time.time()
        audio = engine.speak(part, voice=args.voice)
        dt = time.time() - t
        pieces.append(audio)
        if i < len(parts):
            pieces.append(gap)
        manifest.append({"chunk": i, "chars": len(part), "seconds": round(len(audio) / SR, 2),
                         "wall_seconds": round(dt, 1)})
        print(f"  chunk {i}/{len(parts)}: {len(part)} chars -> {len(audio)/SR:.1f}s "
              f"in {dt:.1f}s", flush=True)

    audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    import soundfile as sf
    sf.write(out, audio, SR, subtype="PCM_16")

    mp3 = out.with_suffix(".mp3")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out),
                    "-ac", "1", "-c:a", "libmp3lame", "-b:a", args.mp3_bitrate, str(mp3)],
                   check=True)

    wall = time.time() - t_all
    dur = len(audio) / SR
    timing = {
        "voice": args.voice,
        "model": args.model,
        "chars": len(text),
        "chunks": len(parts),
        "audio_seconds": round(dur, 2),
        "wall_seconds": round(wall, 1),
        "realtime_factor": round(wall / dur, 3) if dur else None,
        "audio_tokens_estimate": int(dur * 25),
        "paid_cost_usd_estimate": round(dur * 25 / 1_000_000 * 18.0, 3),
        "chunks_manifest": manifest,
    }
    timing_path = out.with_name("timing.json")
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(timing, open(timing_path, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in timing.items() if k != "chunks_manifest"}, indent=1))
    print(f"wrote {out} and {mp3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
