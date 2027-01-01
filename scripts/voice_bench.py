#!/usr/bin/env python3
"""Thirty Gemini voices, one paragraph, every pronunciation error counted.

    python scripts/voice_bench.py render --voice Sadaltager --out out/sadaltager
    python scripts/voice_bench.py audit  --wav out/sadaltager/sadaltager.wav \
        --expected text.txt --out out/sadaltager
    python scripts/voice_bench.py table --runs out --out docs/voice-bench.md

`render` spends API quota (about 47 s of audio a voice). `audit` is whisper large-v3 on CPU and
costs nothing but time. `table` ranks the voices by how many words they actually got wrong.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import time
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


# Number words as they are actually spoken in Egypt, so «١٩٣١» and «ألف وتسعمية وواحد وتلاتين»
# compare equal. A voice that says the wrong number still fails, but as one error, not five.
NUM_WORDS = {
    "واحد": 1, "اتنين": 2, "تلاتة": 3, "تلاته": 3, "تلات": 3, "أربعة": 4, "اربعة": 4, "خمسة": 5,
    "ستة": 6, "سبعة": 7, "تمانية": 8, "تمانيه": 8, "تسعة": 9, "عشرة": 10, "عشره": 10,
    "حداشر": 11, "اتناشر": 12, "تلاتاشر": 13, "أربعتاشر": 14, "خمستاشر": 15, "ستاشر": 16,
    "سبعتاشر": 17, "تمنتاشر": 18, "تسعتاشر": 19,
    "عشرين": 20, "تلاتين": 30, "أربعين": 40, "خمسين": 50, "ستين": 60, "سبعين": 70,
    "تمانين": 80, "تسعين": 90,
    "مية": 100, "ميه": 100, "ميتين": 200, "تلتمية": 300, "ربعممية": 400, "خمسمية": 500,
    "ستمية": 600, "سبعمية": 700, "تمنمية": 800, "تسعمية": 900,
    "ألف": 1000, "الف": 1000, "ألفين": 2000, "الفين": 2000,
}
MULT = {"تلاف": 1000, "الاف": 1000, "آلاف": 1000}
NUM_WORDS = {norm(k): v for k, v in NUM_WORDS.items()}
MULT = {norm(k): v for k, v in MULT.items()}


def as_number(parts: list[str]) -> str | None:
    """«١٩٣١» and «ألف وتسعمية وواحد وتلاتين» both come back as one comparable token."""
    if len(parts) == 1 and parts[0].isdigit():
        return f"NUM{int(parts[0])}"
    if not parts:
        return None
    total = 0
    for p in parts:
        if p in MULT:
            total = (total or 1) * MULT[p]
        elif p in NUM_WORDS:
            total += NUM_WORDS[p]
        else:
            return None
    return f"NUM{total}" if total else None


def tokens(text: str) -> list[tuple[str, str]]:
    """(raw, comparable) pairs. Runs of number words collapse into one comparable token."""
    out: list[tuple[str, str]] = []
    for raw in text.split():
        bare = norm(raw)
        if not bare:
            continue
        out.append((raw, bare))
    return out


def _number_part(bare: str) -> str | None:
    """The number a token carries, with the conjunction peeled off: «وتسعمية» -> «تسعمية»."""
    digits = bare.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    if digits.isdigit():
        return digits
    for cand in (bare, bare[1:] if bare.startswith("و") and len(bare) > 2 else bare):
        if cand in NUM_WORDS or cand in MULT:
            return cand
    return None


def comparable(raws: list[str]) -> list[str]:
    """Collapse adjacent number words, then map to NUM<value>."""
    res, buf = [], []
    for raw in raws:
        bare = norm(raw)
        if not bare:
            continue
        part = _number_part(bare)
        if part:
            buf.append(part)
            continue
        if buf:
            res.append(as_number(buf) or " ".join(buf))
            buf = []
        res.append(bare)
    if buf:
        res.append(as_number(buf) or " ".join(buf))
    return res


def classify(expected: str, heard: str, kind: str) -> str:
    e, h = norm(expected), norm(heard)
    if e.startswith("NUM") or h.startswith("NUM") or e.isdigit() or h.isdigit():
        return "رقم"
    if not e or not h:
        return "قطع"
    if kind == "replace" and re.sub(r"[اأإآ]", "", e) == re.sub(r"[اأإآ]", "", h):
        return "همزة"
    if kind == "replace" and len(e) > 1 and len(h) > 1 and e[:2] == h[:2]:
        return "كلمة"
    return "كلمة"


def pcm_of(path: str, rate: int = 16000) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                          "-ar", str(rate), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32)


def cmd_render(a) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from masry_voice.engines_gemini import Gemini

    text = Path(a.text_file).read_text(encoding="utf-8").strip()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    engine = Gemini(model=a.model, style=a.style or None)
    t = time.time()
    audio = engine.speak(text, voice=a.voice, attempts=a.attempts)
    wall = time.time() - t
    if len(audio) == 0:
        raise SystemExit(f"{a.voice}: nothing came back")
    import soundfile as sf
    wav = out / f"{a.voice.lower()}.wav"
    sf.write(wav, audio, 24000, subtype="PCM_16")
    info = dict(voice=a.voice, model=a.model, style=engine.style, chars=len(text),
                audio_seconds=round(len(audio) / 24000, 2), wall_seconds=round(wall, 1))
    (out / "render.json").write_text(json.dumps(info, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))
    return 0


def cmd_audit(a) -> int:
    from faster_whisper import WhisperModel

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wm = WhisperModel(a.whisper, device="cpu", compute_type="int8")
    segs, _ = wm.transcribe(pcm_of(a.wav), language="ar", beam_size=5, word_timestamps=True)
    heard, times = [], []
    for s in segs:
        for w in (s.words or []):
            heard.append(w.word.strip())
            times.append((round(float(w.start), 2), round(float(w.end), 2)))

    expected_raw = Path(a.expected).read_text(encoding="utf-8").split()
    A, B = comparable(expected_raw), comparable(heard)
    sm = difflib.SequenceMatcher(None, A, B, autojunk=False)
    rows = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        exp = " ".join(A[i1:i2]) or "—"
        got = " ".join(B[j1:j2]) or "—"
        rows.append(dict(kind=classify(A[i1] if i1 < len(A) else "", B[j1] if j1 < len(B) else "",
                                       tag),
                         expected=exp, heard=got,
                         time=times[j1][0] if j1 < len(times) else None))
    matched = sum(b.size for b in sm.get_matching_blocks())
    by_kind: dict[str, int] = {}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    res = dict(voice=a.voice or Path(a.wav).stem, whisper=a.whisper,
               expected_words=len(A), heard_words=len(B), matched_words=matched,
               match_ratio=round(matched / max(len(A), 1), 3),
               errors=len(rows), by_kind=by_kind, differences=rows)
    (out / "audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("voice", "expected_words", "heard_words",
                                          "match_ratio", "errors", "by_kind")},
                     ensure_ascii=False))
    return 0


def cmd_table(a) -> int:
    runs = Path(a.runs)
    rows = []
    for p in sorted(runs.rglob("audit.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        rj = p.with_name("render.json")
        if rj.exists():
            d.update({k: v for k, v in json.loads(rj.read_text(encoding="utf-8")).items()
                      if k in ("audio_seconds", "wall_seconds")})
        rows.append(d)
    if not rows:
        raise SystemExit("no audit.json under " + str(runs))
    rows.sort(key=lambda d: (d["errors"], -d["match_ratio"]))
    lines = ["# Thirty voices, one paragraph", "",
             "Egyptian colloquial instruction, same text for every voice, whisper large-v3 "
             "word-by-word against the script. Fewer errors is better.", "",
             "| rank | voice | errors | matched | errors by kind | audio | notes |",
             "|---|---|---|---|---|---|---|"]
    for i, d in enumerate(rows, 1):
        kinds = ", ".join(f"{k} {v}" for k, v in sorted(d["by_kind"].items())) or "—"
        note = "; ".join(f"«{r['expected']}» ← «{r['heard']}»"
                         for r in d["differences"][:3]) or "clean"
        lines.append(f"| {i} | {d['voice']} | {d['errors']} | "
                     f"{d['matched_words']}/{d['expected_words']} "
                     f"({d['match_ratio']:.0%}) | {kinds} | "
                     f"{d.get('audio_seconds', '—')} s | {note} |")
    lines += ["", f"Generated from {len(rows)} voices."]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (Path(a.out).parent / "voice-bench.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render")
    r.add_argument("--voice", required=True)
    r.add_argument("--text-file", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--model", default="gemini-3.8-flash-tts")
    r.add_argument("--style", default="")
    r.add_argument("--attempts", type=int, default=1,
                   help="1 = a voice that fails once is recorded as failed, not retried")
    r.set_defaults(func=cmd_render)

    u = sub.add_parser("audit")
    u.add_argument("--wav", required=True)
    u.add_argument("--expected", required=True)
    u.add_argument("--out", required=True)
    u.add_argument("--voice", default="")
    u.add_argument("--whisper", default="large-v3")
    u.set_defaults(func=cmd_audit)

    t = sub.add_parser("table")
    t.add_argument("--runs", required=True)
    t.add_argument("--out", required=True)
    t.set_defaults(func=cmd_table)

    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
