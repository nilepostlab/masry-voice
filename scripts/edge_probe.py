#!/usr/bin/env python3
"""One fixed clip through edge-tts, measured where it ran.

    python scripts/edge_probe.py --out out --label ubuntu-22.04 --voice ar-EG-ShakirNeural

The question this answers is not "does edge-tts work" but "does it work from this machine, at
this pace, and does it refuse or throttle". So every number here is measured from the audio that
came back, nothing is estimated, and a refusal is a result: the error is recorded and the job
still writes its probe.json so the summary can show it.

The recipe is the one the show settled on: rate +5%, pitch -15 Hz, one sentence per request,
400 ms between sentences, 1400 ms of air at the end.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import re
import sys
import time

import numpy as np

SR = 24000
RATE = "+5%"
PITCH = "-15Hz"
GAP_S = 0.400
TAIL_S = 1.400
SILENCE_DB = -40.0          # a 10 ms window below this is silence, and the number is written down
WINDOW_S = 0.010
ATTEMPTS = 3                # one dropped call is a flaky network; three is a refusal
RETRY_WAIT_S = 2.0

# About 26 seconds of narration at this pace, taken from the example episode in this repository.
CLIP = (
    "الحكاية بدأت في قرية صغيرة على طرف الدلتا، سنة ألف وتسعمية وواحد وتلاتين. "
    "في يوم واحد، مات تمنتاشر واحد، واتدفنوا كلهم قبل المغرب. "
    "الشيخ قال للناس: اللي يسمع خبط تحت الأرض بالليل، ما يفتحش. "
    "وفي الليلة التالتة، سمعوا الخبط. "
    "والحكاية دي مش حكاية سمعها من حد، دي حكاية واحد كان واقف في النص."
)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!؟?])\s+", text.strip()) if s.strip()]


async def _speak(text: str, voice: str) -> bytes:
    import edge_tts
    communicate = edge_tts.Communicate(text, voice, rate=RATE, pitch=PITCH)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


def speak(text: str, voice: str) -> bytes:
    return asyncio.new_event_loop().run_until_complete(_speak(text, voice))


def decode(raw: bytes) -> np.ndarray:
    import soundfile as sf
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        n = int(round(len(audio) * SR / sr))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    return audio.astype(np.float32)


def measure(wave: np.ndarray, chars: int) -> dict:
    """Duration, pace, how much of it is silence, the longest pause, and the median pitch."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from masry_voice.voicecheck import features

    seconds = len(wave) / SR
    win = max(1, int(SR * WINDOW_S))
    frames = len(wave) // win
    if frames:
        rms = np.sqrt(np.mean(wave[: frames * win].reshape(frames, win) ** 2, axis=1))
        quiet = 20 * np.log10(np.maximum(rms, 1e-9)) < SILENCE_DB
        silent_ratio = float(quiet.mean())
        longest, run = 0, 0
        for q in quiet:
            run = run + 1 if q else 0
            longest = max(longest, run)
        longest_s = longest * WINDOW_S
    else:
        silent_ratio, longest_s = 0.0, 0.0
    return {
        "seconds": round(seconds, 2),
        "chars": chars,
        "chars_per_second": round(chars / seconds, 2) if seconds else None,
        "silence_ratio": round(silent_ratio, 3),
        "longest_pause_s": round(longest_s, 2),
        "median_f0_hz": features(wave)["f0"],
        "peak_dbfs": round(float(20 * np.log10(max(np.abs(wave).max(), 1e-9))), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--label", default="", help="which runner this was, for the table")
    ap.add_argument("--voice", default="ar-EG-ShakirNeural")
    ap.add_argument("--text", default="")
    args = ap.parse_args()

    text = (args.text or CLIP).strip()
    parts = sentences(text)
    os.makedirs(args.out, exist_ok=True)

    gap = np.zeros(int(SR * GAP_S), dtype=np.float32)
    pieces, per_sentence, errors = [], [], []
    started = time.time()
    for i, part in enumerate(parts):
        t = time.time()
        for attempt in range(1, ATTEMPTS + 1):
            try:
                audio = decode(speak(part, args.voice))
                per_sentence.append({"sentence": i, "chars": len(part), "attempt": attempt,
                                     "seconds": round(len(audio) / SR, 2),
                                     "wall_seconds": round(time.time() - t, 2)})
                pieces.append(audio)
                if i < len(parts) - 1:
                    pieces.append(gap)
                break
            except Exception as exc:                  # a refusal is a result, not a crash
                last = exc
                if attempt < ATTEMPTS:
                    time.sleep(RETRY_WAIT_S * attempt)   # 2 s, then 4 s
        else:
            errors.append({"sentence": i, "type": type(last).__name__,
                           "message": str(last)[:400], "attempts": ATTEMPTS})

    wall = time.time() - started
    result = {
        "label": args.label or os.environ.get("RUNNER_LABEL", ""),
        "runner_os": os.environ.get("RUNNER_OS", ""),
        "voice": args.voice,
        "rate": RATE,
        "pitch": PITCH,
        "gap_s": GAP_S,
        "tail_s": TAIL_S,
        "sentences": len(parts),
        "sentences_ok": len(per_sentence),
        "errors": errors,
        "wall_seconds": round(wall, 2),
        "per_sentence": per_sentence,
    }

    if pieces:
        audio = np.concatenate(pieces + [np.zeros(int(SR * TAIL_S), dtype=np.float32)])
        result.update(measure(audio, len(text)))
        result["realtime_factor"] = round(wall / (len(audio) / SR), 3)
        import soundfile as sf
        wav = os.path.join(args.out, "clip.wav")
        sf.write(wav, audio, SR, subtype="PCM_16")
        try:
            sf.write(os.path.join(args.out, "clip.mp3"), audio, SR, format="MP3")
            result["mp3"] = "soundfile"
        except Exception as exc:
            result["mp3"] = f"unavailable: {type(exc).__name__}"
    else:
        result["seconds"] = 0.0

    with open(os.path.join(args.out, "probe.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k != "per_sentence"}, indent=1, ensure_ascii=False))
    return 0 if pieces else 1


if __name__ == "__main__":
    raise SystemExit(main())
