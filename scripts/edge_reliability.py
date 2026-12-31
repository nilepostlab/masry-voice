#!/usr/bin/env python3
"""Does the free edge voice hold up under load, and does it finish a whole episode?

    python scripts/edge_reliability.py repeat  --out out          # 2000 characters, five times
    python scripts/edge_reliability.py episode --out out          # ~74 minutes, once

Two different questions:

* `repeat` is about the failure rate. A dropped connection now and then is survivable if a retry
  fixes it, and fatal if it does not. So it counts attempts, ConnectionClosed failures, retries
  and whether every pass reached the end of the text.
* `episode` is about the end of the line. A 74-minute render that silently stops at minute 60
  looks like a success in every log, so the last sentence is checked in the audio itself: the
  tail has to contain speech, and any silence longer than four seconds inside the speech is
  reported as a cut, with where it is.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edge_probe import GAP_S, PITCH, RATE, SILENCE_DB, SR, TAIL_S, decode, sentences, speak  # noqa: E402

ATTEMPTS = 3
RETRY_WAIT_S = 2.0
CUT_S = 4.0                     # a silence longer than this inside speech is a cut, not a pause
REPEAT_CHARS = 2000
EPISODE_MINUTES = 74
EXAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples",
                       "ep01_after_midnight.txt")


def narration(chars: int = 0) -> str:
    """Narration lines from the repository's own example, repeated until long enough."""
    lines = []
    with open(EXAMPLE, encoding="utf-8") as fh:
        for line in fh:
            bare = line.strip()
            if bare and not bare.startswith("#") and not bare.startswith("["):
                lines.append(bare)
    text = " ".join(lines)
    if not chars:
        return text
    out = text
    while len(out) < chars:
        out += " " + text
    return out[:chars].rsplit(" ", 1)[0] + "."


def render(text: str, voice: str, gap_s: float = GAP_S, progress=print) -> tuple:
    """Sentence by sentence, with the retry count kept. Returns (audio, stats)."""
    parts = sentences(text)
    pieces, stats = [], {"sentences": len(parts), "ok": 0, "attempts": 0, "retries": 0,
                         "connection_closed": 0, "failures": []}
    gap = np.zeros(int(SR * gap_s), dtype=np.float32)
    started = time.time()
    for i, part in enumerate(parts):
        for attempt in range(1, ATTEMPTS + 1):
            stats["attempts"] += 1
            if attempt > 1:
                stats["retries"] += 1
            try:
                audio = decode(speak(part, voice))
                stats["ok"] += 1
                pieces.append(audio)
                if i < len(parts) - 1:
                    pieces.append(gap)
                break
            except Exception as exc:
                name = type(exc).__name__
                if "ConnectionClosed" in name:
                    stats["connection_closed"] += 1
                if attempt == ATTEMPTS:
                    stats["failures"].append({"sentence": i, "type": name,
                                              "message": str(exc)[:300]})
                else:
                    time.sleep(RETRY_WAIT_S * attempt)
        if progress and (i + 1) % 25 == 0:
            progress(f"  {i + 1}/{len(parts)} sentences")
    stats["wall_seconds"] = round(time.time() - started, 1)
    stats["complete"] = stats["ok"] == stats["sentences"]
    audio = np.concatenate(pieces + [np.zeros(int(SR * TAIL_S), dtype=np.float32)]) if pieces \
        else np.zeros(0, dtype=np.float32)
    return audio, stats


def silences(wave: np.ndarray, min_s: float) -> list:
    """Every run of quiet longer than min_s, as (start_s, length_s)."""
    win = int(SR * 0.010)
    frames = len(wave) // win
    if not frames:
        return []
    rms = np.sqrt(np.mean(wave[: frames * win].reshape(frames, win) ** 2, axis=1))
    quiet = 20 * np.log10(np.maximum(rms, 1e-9)) < SILENCE_DB
    runs, start = [], None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * 0.010 >= min_s:
                runs.append((round(start * 0.010, 2), round((i - start) * 0.010, 2)))
            start = None
    if start is not None and (frames - start) * 0.010 >= min_s:
        runs.append((round(start * 0.010, 2), round((frames - start) * 0.010, 2)))
    return runs


def tail_check(wave: np.ndarray) -> dict:
    """Is there speech in the last thirty seconds, and how far is it from the end?"""
    tail = wave[-int(SR * 30):]
    if not len(tail):
        return {"speech_in_last_30s": False}
    win = int(SR * 0.010)
    frames = len(tail) // win
    rms = np.sqrt(np.mean(tail[: frames * win].reshape(frames, win) ** 2, axis=1))
    loud = 20 * np.log10(np.maximum(rms, 1e-9)) >= SILENCE_DB
    last_loud = np.flatnonzero(loud)
    return {
        "speech_in_last_30s": bool(loud.any()),
        "speech_ratio_last_30s": round(float(loud.mean()), 3),
        "seconds_of_speech_in_last_30s": round(float(loud.sum()) * 0.010, 1),
        "trailing_silence_s": round((frames - 1 - last_loud[-1]) * 0.010, 2) if last_loud.size else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["repeat", "episode"])
    ap.add_argument("--out", default="out")
    ap.add_argument("--voice", default="ar-EG-ShakirNeural")
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--chars", type=int, default=REPEAT_CHARS)
    ap.add_argument("--minutes", type=int, default=EPISODE_MINUTES, help="episode length to aim for")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.mode == "repeat":
        text = narration(args.chars)
        passes = []
        for n in range(1, args.passes + 1):
            audio, stats = render(text, args.voice, progress=print)
            stats["pass"] = n
            stats["chars"] = len(text)
            stats["seconds"] = round(len(audio) / SR, 2)
            passes.append(stats)
            print(f"  pass {n}: {stats['ok']}/{stats['sentences']} sentences, "
                  f"{stats['retries']} retries, complete={stats['complete']}", flush=True)
        result = {"mode": "repeat", "voice": args.voice, "rate": RATE, "pitch": PITCH,
                  "chars": len(text), "passes": passes,
                  "complete_every_pass": all(p["complete"] for p in passes),
                  "total_sentences": sum(p["sentences"] for p in passes),
                  "total_attempts": sum(p["attempts"] for p in passes),
                  "total_retries": sum(p["retries"] for p in passes),
                  "total_connection_closed": sum(p["connection_closed"] for p in passes)}
    else:
        chars = int(args.minutes * 60 * 10.4)             # ~10.4 characters a second, measured
        text = narration(chars)
        audio, stats = render(text, args.voice, progress=print)
        seconds = len(audio) / SR
        result = {"mode": "episode", "voice": args.voice, "rate": RATE, "pitch": PITCH,
                  "target_minutes": args.minutes, "chars": len(text),
                  "audio_seconds": round(seconds, 1), "audio_minutes": round(seconds / 60, 2),
                  "realtime_factor": round(stats["wall_seconds"] / seconds, 3) if seconds else None,
                  "stats": stats,
                  "cuts_over_4s": silences(audio, CUT_S),
                  "tail": tail_check(audio)}
        import soundfile as sf
        sf.write(os.path.join(args.out, "episode.wav"), audio, SR, subtype="PCM_16")
        try:
            sf.write(os.path.join(args.out, "episode.mp3"), audio, SR, format="MP3")
        except Exception as exc:
            result["mp3"] = f"unavailable: {type(exc).__name__}"
        print(f"  episode: {result['audio_minutes']} min, complete={stats['complete']}, "
              f"cuts={len(result['cuts_over_4s'])}, tail={result['tail']}", flush=True)

    with open(os.path.join(args.out, "reliability.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k not in ("passes", "stats")},
                     indent=1, ensure_ascii=False))
    return 0 if result.get("complete_every_pass", result.get("stats", {}).get("complete")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
