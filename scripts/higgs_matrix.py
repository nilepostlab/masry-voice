#!/usr/bin/env python3
"""The full test matrix for the Egyptian 4 B checkpoint, one case per runner.

    python scripts/higgs_matrix.py render --case base --out out
    python scripts/higgs_matrix.py merge  --dir artifacts --out matrix

Cases: base, base-repeat-1, base-repeat-2 (the same text on three machines), tashkeel-partial,
tashkeel-full, letters, neutral. Every render records wall time, realtime factor, peak RAM and
what whisper hears back, so an error shows up written as well as heard.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

SR = 24000
LABEL_VOICE = "ar-EG-SalmaNeural"

BASE = "اتولدت في القاهرة، وما شفتش الدلتا في حياتي غير من شباك القطر."
PARTIAL = "اتْوَلَدْت في القاهرة، وما شفتش الدِّلْتا في حياتي غير من شباك القُطْر."
LETTERS = ("ضرب الظابط ضربة قاضية، وطلع غبار كثيف، وخلّى الحارس يصرخ من الخوف. "
           "الشيخ عبد الرحمن، والأستاذ مصطفى شعبان، والست فاطمة، والعم صابر.")
NEUTRAL = ("النهاردة الجو حر شوية، بس أحسن من امبارح. هتيجي الساعة كام؟ "
           "العدد ألف وتسعمية وواحد وتلاتين مش رقم عادي، ده سنة. "
           "أنا ساكن في فيصل، جنب شارع محمود حسن إسماعيل.")

CASES = {
    "base": ("بدون تشكيل", BASE),
    "base-repeat-1": ("نفس الجملة، رانر تاني", BASE),
    "base-repeat-2": ("نفس الجملة، رانر تالت", BASE),
    "tashkeel-partial": ("تشكيل يدوي للكلمات الصعبة", PARTIAL),
    "letters": ("مخارج الحروف والأسماء", LETTERS),
    "neutral": ("كلام محايد بره القصة", NEUTRAL),
}


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def pcm_of(path: str, rate: int = 16000) -> np.ndarray:
    return np.frombuffer(run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le",
                              "-ac", "1", "-ar", str(rate), "-"],
                             capture_output=True).stdout, dtype=np.float32)


def to_wav(src: str, dst: str, level: bool = False, atempo: float = 1.0) -> str:
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-ac", "1", "-ar", str(SR)]
    filters = []
    if atempo != 1.0:
        while atempo < 0.5:
            filters.append("atempo=0.5")
            atempo /= 0.5
        filters.append(f"atempo={atempo:.4f}")
    if level:
        filters.append("loudnorm=I=-18.9:TP=-1.5:LRA=11")
    if filters:
        cmd += ["-af", ",".join(filters)]
    run(cmd + [dst])
    return dst


def render(case: str, out: Path, whisper: str) -> dict:
    from faster_whisper import WhisperModel
    wm = WhisperModel(whisper, device="cpu", compute_type="int8")
    label, text = CASES[case]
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

    t1 = time.time()
    pcm = b"".join(S.synth_pcm(text, os.environ.get("HIGGS_VOICE", "noselleel")))
    gen = time.time() - t1
    audio = np.clip(np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0, -1, 1)
    dur = len(audio) / float(S.SR)
    raw = out / f"{case}.wav"
    with wave.open(str(raw), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(S.SR))
        w.writeframes((audio * 32767).astype("<i2").tobytes())

    segs, _ = wm.transcribe(pcm_of(str(raw)), language="ar", beam_size=5)
    heard = " ".join(s.text.strip() for s in segs).strip()
    rec = dict(case=case, label=label, text=text, heard=heard,
               audio_seconds=round(dur, 2), wall_seconds=round(gen, 1),
               load_seconds=round(load, 1), rtf=round(gen / dur, 2) if dur else None,
               peak_dbfs=round(20 * np.log10(max(float(np.max(np.abs(audio))), 1e-9)), 2),
               max_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
               whisper=whisper)
    (out / f"{case}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("case", "audio_seconds", "wall_seconds", "rtf",
                                          "max_rss_mb", "heard")}, ensure_ascii=False), flush=True)
    return rec


def say(text: str, dst: str) -> str:
    mp3 = dst + ".mp3"
    run(["edge-tts", "--voice", LABEL_VOICE, "--text", text, "--write-media", mp3])
    return to_wav(mp3, dst)


def merge(directory: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    recs = {}
    for p in directory.rglob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and d.get("case"):
            recs.setdefault(d["case"], d)
    clips = {p.stem: str(p) for p in directory.rglob("*.wav")}

    plan = []                                   # (spoken label, case, atempo)
    if "base" in clips:
        for f in (1.0, 0.85, 0.75, 0.68):
            name = "سرعة خام" if f == 1.0 else f"سرعة {f}"
            plan.append((f"اختبار السرعة. {name}.", "base", f))
    plan.append(("اختبار التشكيل. بدون تشكيل.", "base", 1.0))
    plan.append(("اختبار التشكيل. تشكيل يدوي للكلمات الصعبة.", "tashkeel-partial", 1.0))
    plan.append(("اختبار التشكيل. تشكيل كامل.", "tashkeel-full", 1.0))
    plan.append(("اختبار مخارج الحروف والأسماء المصرية.", "letters", 1.0))
    plan.append(("اختبار كلام محايد بره القصة.", "neutral", 1.0))
    for i, c in enumerate(("base", "base-repeat-1", "base-repeat-2"), start=1):
        plan.append((f"اختبار الثبات. نفس الجملة على رانر رقم {i}.", c, 1.0))

    pieces, rows, n = [], [], 0
    for label, case, tempo in plan:
        src = clips.get(case)
        if not src:
            rows.append(dict(label=label, case=case, ok=False))
            continue
        pieces.append(say(label, str(out / f"label-{n:02d}.wav")))
        pieces.append(to_wav(src, str(out / f"clip-{n:02d}.wav"), level=True, atempo=tempo))
        n += 1
        r = recs.get(case, {})
        rows.append(dict(label=label, case=case, atempo=tempo, ok=True,
                         audio_seconds=r.get("audio_seconds"), wall_seconds=r.get("wall_seconds"),
                         rtf=r.get("rtf"), max_rss_mb=r.get("max_rss_mb"),
                         heard=r.get("heard")))

    listing = out / "list.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in pieces), encoding="utf-8")
    mp3 = out / "higgs-matrix.mp3"
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-ac", "1", "-ar", str(SR), "-c:a", "libmp3lame", "-b:a", "64k", str(mp3)])
    total = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                       "-of", "csv=p=0", str(mp3)], capture_output=True, text=True).stdout.strip())
    (out / "higgs-matrix.json").write_text(json.dumps(dict(seconds=round(total, 1), rows=rows),
                                                      ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    print(f"{mp3} {total/60:.2f} min")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--case", required=True)
    r.add_argument("--out", default="out")
    r.add_argument("--whisper", default="small")
    m = sub.add_parser("merge")
    m.add_argument("--dir", default="artifacts")
    m.add_argument("--out", default="matrix")
    a = ap.parse_args()

    if a.cmd == "render":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        case = a.case
        if case == "tashkeel-full":
            import mishkal.tashkeel as mt
            global CASES
            CASES = dict(CASES)
            CASES["tashkeel-full"] = ("تشكيل كامل تلقائي",
                                      mt.TashkeelClass().tashkeel(BASE))
            print("full tashkeel:", CASES["tashkeel-full"][1], flush=True)
        render(case, out, a.whisper)
        return 0
    return merge(Path(a.dir), Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())
