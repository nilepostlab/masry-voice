#!/usr/bin/env python3
"""Masri-Higgs on three minutes of the show's own narration, measured end to end.

    python scripts/higgs_long.py --rss URL --minutes 3 --out out

Takes a real stretch of a published episode, transcribes it so there is an exact reference,
renders it with the Egyptian Higgs checkpoint at its own speed, then transcribes what came out
and reports how much of the original the model actually said.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import resource
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

SR = 24000


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def pcm_of(path: str, rate: int = 16000) -> np.ndarray:
    return np.frombuffer(run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le",
                              "-ac", "1", "-ar", str(rate), "-"],
                             capture_output=True).stdout, dtype=np.float32)


def words_of(text: str) -> list[str]:
    return [w for w in re.sub(r"[^\w\s]", " ", text).split() if w]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rss", default="")
    ap.add_argument("--text-file", default="", help="render this text instead of an episode")
    ap.add_argument("cmd", nargs="?", default="run")
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--skip", type=float, default=20.0, help="seconds of intro to skip")
    ap.add_argument("--out", default="out")
    ap.add_argument("--whisper", default="medium")
    ap.add_argument("--voice", default="noselleel")
    ap.add_argument("--lexicon", default="", help="hand diacritics applied to the text first")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "asr":
        from faster_whisper import WhisperModel
        wm2 = WhisperModel(args.whisper, device="cpu", compute_type="int8")
        segs2, _ = wm2.transcribe(pcm_of(str(out / "higgs-long.wav")), language="ar",
                                  beam_size=5, vad_filter=True)
        print(json.dumps({"heard": " ".join(x.text.strip() for x in segs2).strip()},
                         ensure_ascii=False))
        return 0

    from faster_whisper import WhisperModel
    wm = WhisperModel(args.whisper, device="cpu", compute_type="int8")
    if args.text_file:
        text = " ".join(Path(args.text_file).read_text(encoding="utf-8").split())
    else:
        xml = urllib.request.urlopen(args.rss, timeout=90).read().decode("utf-8", "replace")
        urls = re.findall(r'<enclosure[^>]*url="([^"]+)"', xml)
        src = out / "episode.mp3"
        urllib.request.urlretrieve(urls[args.episode - 1], src)
        body = out / "body.wav"
        run(["ffmpeg", "-v", "error", "-y", "-ss", str(args.skip), "-t", str(args.minutes * 60),
             "-i", str(src), "-ac", "1", "-ar", str(SR), str(body)])
        segs, _ = wm.transcribe(pcm_of(str(body)), language="ar", beam_size=5, vad_filter=True)
        text = " ".join(s.text.strip() for s in segs).strip()
    if args.lexicon:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
        from apply_lexicon import apply as apply_lex, load as load_lex
        text = apply_lex(text, load_lex(args.lexicon))
    (out / "text.txt").write_text(text, encoding="utf-8")
    print("input words", len(words_of(text)), flush=True)

    repo = os.environ["MASRI_DIR"]
    sys.path.insert(0, os.path.join(repo, "serving"))
    os.environ.setdefault("MODEL_DIR", repo)
    os.environ.setdefault("REFS_DIR", os.path.join(repo, "serving", "refs"))
    t0 = time.time()
    import serve_openai as S

    orig_gen = S.gen_raw

    def capped(*a, **kw):
        kw.setdefault("max_frames", int(os.environ.get("HIGGS_MAX_FRAMES", "320")))
        return orig_gen(*a, **kw)

    S.gen_raw = capped
    load = time.time() - t0
    print(f"model loaded in {load:.0f} s", flush=True)

    t1 = time.time()
    pcm = b"".join(S.synth_pcm(text, args.voice))
    gen = time.time() - t1
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    dur = len(audio) / float(S.SR)
    raw = out / "higgs-long.wav"
    with wave.open(str(raw), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(S.SR))
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-ac", "1", "-ar", str(SR),
         "-c:a", "libmp3lame", "-b:a", "96k", str(out / "higgs-long.mp3")])

    proc = subprocess.run([sys.executable, os.path.abspath(__file__), "asr",
                           "--out", str(out), "--whisper", args.whisper],
                          capture_output=True, text=True, check=True)
    back = json.loads(proc.stdout.strip().splitlines()[-1])["heard"]
    (out / "heard.txt").write_text(back, encoding="utf-8")
    a, b = words_of(text), words_of(back)
    match = difflib.SequenceMatcher(None, a, b)
    recall = match.ratio()

    rec = dict(
        input_words=len(a), heard_words=len(b),
        audio_seconds=round(dur, 1), wall_seconds=round(gen, 1), load_seconds=round(load, 1),
        rtf=round(gen / dur, 2) if dur else None,
        words_per_second=round(len(b) / dur, 2) if dur else None,
        peak_dbfs=round(20 * np.log10(max(float(np.max(np.abs(audio))), 1e-9)), 2),
        max_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        text_match=round(recall, 3),
        first_words_in=text[:90], first_words_out=back[:90],
    )
    (out / "higgs-long.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
