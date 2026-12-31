"""Measure whether one character keeps one voice across lines.

    python -m masry_voice.cli voicecheck --engine tinyvoca --voice arzcs_male

Renders the same lines twice, in one process, and reports per line: median F0, spectral
centroid, and whether two separate renders are bit-identical. Two lines of the same character
will differ in F0 — that is intonation, not a different person. What must not differ is the
same line rendered twice.
"""
from __future__ import annotations
import numpy as np

SR = 24000
LINES = [
    "الحكاية بدأت في قرية صغيرة على طرف الدلتا، سنة ألف وتسعمية وواحد وتلاتين.",
    "وفي الليلة التالتة، سمعوا الخبط.",
    "الشيخ قال للناس: اللي يسمع خبط تحت الأرض بالليل، ما يفتحش.",
]


def features(w: np.ndarray) -> dict:
    f0s = []
    for i in range(0, len(w) - 1024, 512):
        x = w[i:i + 1024].astype(np.float64)
        if np.sqrt((x ** 2).mean()) < 0.02:
            continue
        x = x - x.mean()
        ac = np.correlate(x, x, "full")[len(x) - 1:]
        lo, hi = int(SR / 400), int(SR / 60)
        seg = ac[lo:hi]
        if len(seg):
            p = int(np.argmax(seg)) + lo
            if p > 0:
                f0s.append(SR / p)
    n = min(len(w), SR * 2)
    spec = np.abs(np.fft.rfft(w[:n] * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1 / SR)
    return {"f0": round(float(np.median(f0s)), 1) if f0s else 0.0,
            "centroid": round(float((spec * freqs).sum() / max(spec.sum(), 1e-9)), 1),
            "seconds": round(len(w) / SR, 2)}


def run(engine, voice: str, lexicon: dict | None = None, log=print):
    from .render import render_line
    first, second = {}, {}
    for i, line in enumerate(LINES):
        first[i] = render_line(engine, line, voice, lexicon=lexicon)
    for i, line in enumerate(LINES):
        second[i] = render_line(engine, line, voice, lexicon=lexicon)
    log(f"voice {voice!r}, {len(LINES)} lines, rendered twice")
    log(f"{'line':>4}  {'f0':>7}  {'centroid':>9}  {'sec':>5}  identical")
    for i in first:
        f = features(first[i])
        same = (len(first[i]) == len(second[i]) and
                np.array_equal(first[i], second[i]))
        log(f"{i:>4}  {f['f0']:>7}  {f['centroid']:>9}  {f['seconds']:>5}  {same}")
    f0s = [features(first[i])["f0"] for i in first if features(first[i])["f0"]]
    if f0s:
        spread = max(f0s) - min(f0s)
        log(f"F0 spread across lines: {spread:.1f} Hz "
            f"({12 * np.log2(max(f0s) / min(f0s)):.1f} semitones) — intonation, not a new person")
    return {i: features(first[i]) for i in first}
