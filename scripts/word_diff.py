#!/usr/bin/env python3
"""Every word the model got wrong, with its place and time in the clip.

    python scripts/word_diff.py --wav merged.wav --expected expected.txt --out diff

The expected text is what the script was supposed to say (after the lexicon); the heard text is
whisper large-v3 on the rendered audio. Orthographic noise (hamza forms, ة/ه, ى/ي, diacritics,
punctuation) is normalised away so the list holds pronunciation errors, not spelling variants.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")


def norm(w: str) -> str:
    w = DIACRITICS.sub("", w)
    # Arabic punctuation lives inside the Arabic block (، is U+060C), so keep letters only
    w = re.sub(r"[^\u0621-\u063A\u0641-\u064A0-9]", "", w)
    w = w.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    w = w.replace("ى", "ي").replace("ة", "ه")
    return w


def pcm_of(path: str, rate: int = 16000) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                          "-ar", str(rate), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--expected", required=True)
    ap.add_argument("--out", default="diff")
    ap.add_argument("--whisper", default="large-v3")
    a = ap.parse_args()

    from faster_whisper import WhisperModel
    wm = WhisperModel(a.whisper, device="cpu", compute_type="int8")
    segs, _ = wm.transcribe(pcm_of(a.wav), language="ar", beam_size=5, word_timestamps=True)

    heard, times = [], []
    for s in segs:
        for w in (s.words or []):
            heard.append(w.word.strip())
            times.append((round(float(w.start), 2), round(float(w.end), 2)))

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from voice_bench import comparable

    expected_words = Path(a.expected).read_text(encoding="utf-8").split()
    # «١٩٣١» and «ألف وتسعمية وواحد وتلاتين» are the same words said correctly: collapse number
    # words on both sides so a right number is not counted as an error and a wrong one counts once
    A = comparable(expected_words)
    B = comparable(heard)
    sm = difflib.SequenceMatcher(None, A, B, autojunk=False)

    rows = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        rows.append(dict(
            kind=tag,
            expected=" ".join(expected_words[i1:i2]),
            heard=" ".join(heard[j1:j2]),
            expected_index=i1 + 1,
            time=times[j1][0] if j1 < len(times) else None,
        ))

    total = len(A)
    wrong = sum(len(expected_words[r["expected_index"] - 1:][:0]) for r in rows) or 0
    matched = sum(b.size for b in sm.get_matching_blocks())
    out = dict(whisper=a.whisper, expected_words=total, heard_words=len(B),
               matched_words=matched, match_ratio=round(matched / max(total, 1), 3),
               differences=rows, expected_tokens=A, heard_tokens=B)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "word-diff.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("expected_words", "heard_words", "matched_words",
                                          "match_ratio")}, ensure_ascii=False))
    print(f"{len(rows)} differences written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
