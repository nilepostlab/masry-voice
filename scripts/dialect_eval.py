#!/usr/bin/env python3
"""Measure, on generated audio, whether a voice is really Sa'idi and not Cairene with Sa'idi words.

Impressions do not settle a dialect. Two acoustic facts do most of the work, and both are numbers:

  qaf   Egyptian Arabic writes ق for three different sounds. Cairene says it as a glottal stop
        [ʔ] (قال -> [ʔaːl]); Upper Egypt says [g] (قال -> [gaːl]); MSA says [q]. A voiced stop has a
        voiced closure and a release burst; a glottal stop has neither. That difference is
        measurable without ears.
  imala Cairene raises and fronts long /aː/ towards [eː] in many words; Sa'idi keeps it open. F1 of
        the vowel tells them apart: open [aː] sits high (roughly 650-800 Hz), raised [eː] low
        (roughly 400-600 Hz).

    python scripts/dialect_eval.py --selftest
    python scripts/dialect_eval.py --dir samples/saidi --label saidi
    python scripts/dialect_eval.py --manifest pairs.csv --json out.json

Input is one word per wav (generate each word on its own so the onset is unambiguous), or a csv with
`file` and `word` columns. The word is used only to know whether a qaf is expected at the onset and
whether the word has a long /aː/; nothing here reads the transcript.

The absolute thresholds below are starting points. The real test is relative: measure the same two
numbers on human reference recordings of each dialect and require the model's output to land closer
to the reference of the dialect it claims, by more than the spread inside the reference. The tool
prints the spread so that comparison is possible.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np

SR_MIN = 8000


# ---------------------------------------------------------------- signal helpers
def load(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr < SR_MIN:
        raise SystemExit(f"{path}: {sr} Hz is too low for formant work")
    return x, sr


def frames(x: np.ndarray, sr: int, win: float = 0.025, hop: float = 0.005) -> np.ndarray:
    n, h = int(win * sr), int(hop * sr)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    idx = range(0, len(x) - n + 1, h)
    return np.stack([x[i:i + n] for i in idx])


def band_db(F: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    spec = np.abs(np.fft.rfft(F * np.hanning(F.shape[1]), axis=1)) ** 2
    freqs = np.fft.rfftfreq(F.shape[1], 1 / sr)
    sel = (freqs >= lo) & (freqs < hi)
    return 10 * np.log10(spec[:, sel].sum(axis=1) + 1e-12)


def periodicity(F: np.ndarray, sr: int, f0_min: float = 60.0, f0_max: float = 400.0) -> np.ndarray:
    out = np.empty(len(F))
    lo, hi = int(sr / f0_max), int(sr / f0_min)
    for i, fr in enumerate(F):
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, mode="full")[len(fr) - 1:]
        if ac[0] <= 0:
            out[i] = 0.0
            continue
        seg = ac[lo:hi] if hi < len(ac) else ac[lo:]
        out[i] = float(seg.max() / ac[0]) if len(seg) else 0.0
    return out


def lpc_formants(seg: np.ndarray, sr: int, order: int = 0) -> list[float]:
    # 12 coefficients at 16 kHz, 14 at 24 kHz. Higher orders fit the harmonic structure of the
    # excitation instead of the vocal tract and invent poles in the thousands of Hz.
    order = order or (12 if sr <= 18000 else 14)
    seg = seg * np.hamming(len(seg))
    seg = np.append(seg[0], seg[1:] - 0.63 * seg[:-1])  # pre-emphasis
    r = np.correlate(seg, seg, mode="full")[len(seg) - 1:len(seg) + order]
    if r[0] <= 0:
        return []
    a = np.zeros(order + 1)
    a[0] = 1.0
    err = r[0]
    for i in range(1, order + 1):
        acc = r[i] + sum(a[j] * r[i - j] for j in range(1, i))
        k = -acc / err if err else 0.0
        a[1:i + 1] = a[1:i + 1] + k * a[i - 1::-1][:i]
        err *= (1 - k * k)
        if err <= 0:
            break
    roots = [z for z in np.roots(a) if np.imag(z) > 0.01]
    f = sorted(np.angle(z) * sr / (2 * np.pi) for z in roots)
    bw = [abs(np.log(abs(z))) * sr / np.pi for z in roots]
    return [float(fi) for fi, b in zip(f, bw) if 200 < fi < sr / 2 - 200 and b < 500]


# ---------------------------------------------------------------- qaf
def classify_onset(x: np.ndarray, sr: int) -> dict:
    """Label the first consonant of an isolated word: g (voiced stop), q (voiceless stop), ʔ, unclear."""
    env = band_db(frames(x, sr), sr, 80, sr / 2 - 200)
    keep = np.where(env > env.max() - 40)[0]
    if not len(keep):
        return dict(label="unclear", why="silent")
    start = max(0, keep[0] - 2)
    x = x[start * int(0.005 * sr):]
    F = frames(x, sr)
    if len(F) < 20:
        return dict(label="unclear", why="too short")
    low = band_db(F, sr, 80, 1500)
    high = band_db(F, sr, 2000, 6000)
    per = periodicity(F, sr)
    vowel = slice(min(len(F) - 1, 25), min(len(F), 60))
    v_high = float(np.median(high[vowel])) if len(F) > 25 else float(high.max())
    v_low = float(np.median(low[vowel])) if len(F) > 25 else float(low.max())

    burst = None
    for i in range(2, min(len(F) - 3, 60)):
        if high[i] - high[i - 2] >= 10 and high[i] > v_high + 3:
            burst = i
            break
    pre = slice(max(0, (burst or 8) - 16), max(1, (burst or 8) - 1))
    pre_per = float(np.median(per[pre]))
    pre_low = float(np.median(low[pre]))

    if burst is not None:
        voiced_closure = pre_per >= 0.30 and pre_low > v_low - 25 and pre_low < v_low + 3
        label = "g" if voiced_closure else "q"
        return dict(label=label, burst=burst, pre_periodicity=round(pre_per, 2),
                    pre_low_db=round(pre_low - v_low, 1), why="burst + voiced closure" if voiced_closure
                    else "burst, no voiced closure")
    # no burst: a glottal onset starts the vowel directly, often with irregular voicing
    onset = next((i for i in range(len(F)) if low[i] > v_low - 6), 0)
    abrupt = onset <= 4
    return dict(label="ʔ" if abrupt else "unclear", onset_frame=onset, pre_periodicity=round(pre_per, 2),
                why="no burst, direct vowel onset" if abrupt else "no burst, gradual onset")


# ---------------------------------------------------------------- imala
def vowel_f1(x: np.ndarray, sr: int) -> float | None:
    F = frames(x, sr, win=0.04, hop=0.005)
    per = periodicity(F, sr)
    lo = band_db(F, sr, 80, 1500)
    voiced = np.where((per > 0.45) & (lo > lo.max() - 12))[0]
    if len(voiced) < 6:
        return None
    seg = slice(voiced[len(voiced) // 2 - 2], voiced[len(voiced) // 2 + 3])
    i = seg.start * int(0.005 * sr)
    win = int(0.04 * sr)
    chunk = x[i:i + win]
    if len(chunk) < win // 2:
        return None
    f = lpc_formants(chunk, sr)
    return f[0] if f else None


def measure(path: str, word: str = "") -> dict:
    x, sr = load(path)
    out = dict(file=str(path), word=word)
    if word.startswith("ق") or "ق" in word[:1]:
        out["qaf"] = classify_onset(x, sr)
    if "ا" in word or "ا" in word:
        f1 = vowel_f1(x, sr)
        if f1:
            out["f1_hz"] = round(f1, 1)
    return out


# ---------------------------------------------------------------- self test
def _vowel(sr: int, f1: float, dur: float = 0.25, f0: float = 120.0) -> np.ndarray:
    from scipy.signal import lfilter
    n = int(dur * sr)
    src = np.zeros(n)
    src[::int(sr / f0)] = 1.0
    y = src
    for f, bw in ((f1, 90.0), (1500.0, 120.0), (2600.0, 160.0)):
        r = np.exp(-np.pi * bw / sr)
        th = 2 * np.pi * f / sr
        y = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], y)
    return y / (np.abs(y).max() + 1e-9) * 0.5


def _closure(sr: int, dur: float = 0.06, f0: float = 120.0) -> np.ndarray:
    from scipy.signal import lfilter
    n = int(dur * sr)
    src = np.zeros(n)
    src[::int(sr / f0)] = 1.0
    r = np.exp(-np.pi * 200 / sr)
    th = 2 * np.pi * 200 / sr
    y = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], src)
    return y / (np.abs(y).max() + 1e-9) * 0.05


def _burst(sr: int, dur: float = 0.012) -> np.ndarray:
    from scipy.signal import butter, lfilter
    n = int(dur * sr)
    noise = np.random.default_rng(0).normal(0, 1, n)
    b, a = butter(4, 2000 / (sr / 2), btype="high")
    return lfilter(b, a, noise) * 0.4


def selftest() -> int:
    sr = 24000
    sil = np.zeros(int(0.06 * sr))
    cases = {
        "g": np.concatenate([sil, _closure(sr), _burst(sr), _vowel(sr, 700)]),
        "q": np.concatenate([sil, np.zeros(int(0.06 * sr)), _burst(sr), _vowel(sr, 700)]),
        "ʔ": np.concatenate([sil, _vowel(sr, 700)]),
    }
    ok = True
    for want, sig in cases.items():
        got = classify_onset(sig, sr)["label"]
        print(f"  onset {want!r:5s} -> {got!r:5s} {'ok' if got == want else 'MISMATCH'}")
        ok &= got == want
    for want in (700.0, 500.0):
        f = vowel_f1(_vowel(sr, want), sr)
        got = round(f, 1) if f else None
        good = got is not None and abs(got - want) <= 100
        print(f"  F1 {want:.0f} Hz -> {got} {'ok' if good else 'MISMATCH'}")
        ok &= good
    print("selftest", "passed" if ok else "FAILED")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    items: list[tuple[str, str]] = []
    if args.dir:
        items = [(str(p), p.stem) for p in sorted(Path(args.dir).glob("*.wav"))]
    elif args.manifest:
        with open(args.manifest, encoding="utf-8") as fh:
            items = [(r["file"], r.get("word", "")) for r in csv.DictReader(fh)]
    else:
        ap.error("give --dir, --manifest or --selftest")

    rows = [measure(f, w) for f, w in items]
    qaf = [r["qaf"]["label"] for r in rows if "qaf" in r]
    f1s = [r["f1_hz"] for r in rows if "f1_hz" in r]
    summary = dict(label=args.label, words=len(rows),
                   qaf={k: qaf.count(k) for k in ("g", "q", "ʔ", "unclear")},
                   qaf_voiced_stop_rate=round(qaf.count("g") / len(qaf), 3) if qaf else None,
                   f1_median=round(statistics.median(f1s), 1) if f1s else None,
                   f1_spread=round(statistics.pstdev(f1s), 1) if len(f1s) > 1 else None,
                   f1_n=len(f1s))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
