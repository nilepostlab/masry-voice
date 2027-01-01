#!/usr/bin/env python3
"""Transcribe each chunk wav and diff it against the text it was rendered from."""
from __future__ import annotations

import argparse, difflib, json, re, subprocess
from pathlib import Path

import numpy as np

DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")


def norm(w: str) -> str:
    w = DIACRITICS.sub("", w)
    w = re.sub(r"[^\u0621-\u063A\u0641-\u064A0-9]", "", w)
    return w.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")


def pcm_of(path: str, rate: int = 16000) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                          "-ar", str(rate), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wavs", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", default="work/audit.json")
    ap.add_argument("--whisper", default="large-v3")
    a = ap.parse_args()

    from faster_whisper import WhisperModel
    wm = WhisperModel(a.whisper, device="cpu", compute_type="int8")

    rows = []
    for wav in sorted(Path(a.wavs).glob("chunk-*.wav")):
        idx = wav.stem.split("-")[-1]
        tfile = Path(a.texts) / f"c-{idx}.txt"
        expected = tfile.read_text(encoding="utf-8").split()
        segs, _ = wm.transcribe(pcm_of(str(wav)), language="ar", beam_size=5)
        heard = [w.strip() for s in segs for w in s.text.split()]
        A = [norm(w) for w in expected if norm(w)]
        B = [norm(w) for w in heard if norm(w)]
        sm = difflib.SequenceMatcher(None, A, B, autojunk=False)
        diffs = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            diffs.append(dict(kind=tag, expected=" ".join(A[i1:i2]), heard=" ".join(B[j1:j2])))
        rows.append(dict(chunk=wav.name, words=len(A), heard_words=len(B),
                         ratio=round(sm.ratio(), 3), diffs=diffs))
        print(wav.name, "ratio", round(sm.ratio(), 3), "diffs", len(diffs), flush=True)
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
