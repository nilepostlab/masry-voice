#!/usr/bin/env python3
"""Strong open TTS models, cloned from the show's own 60 s reference.

    python scripts/clone_strong.py ref    --url URL --out ref
    python scripts/clone_strong.py render --model voxcpm --ref ref/ref12.wav --ref-json ref/ref.json --out out
    python scripts/clone_strong.py merge  --dir artifacts --ref ref/ref20.wav --out clone-strong

Every model gets the same reference, the same test clip and the same measurement, taken on the
machine that rendered it: audio seconds out, wall seconds in, realtime factor, peak, RAM.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import resource
import subprocess
import sys
import time
import traceback
import wave
from pathlib import Path

import numpy as np

SR = 24000
LABEL_VOICE = "ar-EG-SalmaNeural"
TEXT = (
    "الحكاية بدأت في قرية صغيرة على طرف الدلتا، سنة ألف وتسعمية وواحد وتلاتين. "
    "اتولدت في القاهرة، وما شفتش الدلتا في حياتي غير من شباك القطر."
)

MODELS = {
    "habibi": dict(
        label="حبيبي، إف فايف المصرية", licence="Apache-2.0", params="0.34B",
        family="F5-TTS (Habibi EGY)",
        note="F5-TTS مدرّبة على اللهجة المصرية؛ رخصة Apache للنسخة المصرية تحديدًا"),
    "voxcpm": dict(
        label="فوكس سي بي إم إتنين", licence="Apache-2.0", params="2B",
        family="VoxCPM2",
        note="٣٠ لغة منها العربي، كلون من مقطع قصير، خرج ٤٨ كيلوهرتز"),
    "masrihiggs": dict(
        label="مصري هجز تلاتة", licence="higgs-audio-v3 (شروط خاصة)", params="4B",
        family="Higgs v3 Egyptian",
        note="مدرب على ٩٨ ساعة كلام مصري؛ بيستخدم الصوت المدمج noselleel"),
    "f5": dict(
        label="إف فايف تي تي إس الأساسي", licence="CC-BY-NC-4.0", params="0.34B",
        family="F5-TTS base",
        note="أقوى عمارة كلون مفتوحة، بس متدرّبة على إنجليزي وصيني"),
    "xtts": dict(
        label="إكس تي تي إس إتنين", licence="CPML (غير تجاري)", params="0.47B",
        family="XTTS-v2",
        note="١٧ لغة منها العربي، كلون من ٦ ثواني"),
}
ORDER = ["habibi", "voxcpm", "masrihiggs", "f5", "xtts"]


def dbfs(x: float) -> float:
    return 20.0 * float(np.log10(max(float(x), 1e-9)))


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def to_wav(src: str, dst: str, seconds: float | None = None, level: bool = False) -> str:
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-i", src, "-ac", "1", "-ar", str(SR)]
    if level:
        # the same level for every clip, so the ear compares voices and not loudness
        cmd += ["-af", "loudnorm=I=-18.9:TP=-1.5:LRA=11"]
    run(cmd + [dst])
    return dst


# ---------------------------------------------------------------- ref


def cmd_ref(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = str(out / "source")
    run(["curl", "-fsSL", a.url, "-o", src])
    dur = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "csv=p=0", src], capture_output=True, text=True).stdout.strip())
    # 60 s of the published episode, levelled to the show's own -18.9 LUFS
    run(["ffmpeg", "-v", "error", "-y", "-i", src, "-t", str(min(60.0, dur)),
         "-ac", "1", "-ar", str(SR), "-af", "loudnorm=I=-18.9:TP=-1.5:LRA=11",
         str(out / "ref60.wav")])

    from faster_whisper import WhisperModel
    model = WhisperModel(a.whisper, device="cpu", compute_type="int8")
    # decode with ffmpeg rather than PyAV: faster-whisper's own decoder breaks on PyAV 19
    pcm = np.frombuffer(run(["ffmpeg", "-v", "error", "-i", str(out / "ref60.wav"),
                             "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                            capture_output=True).stdout, dtype=np.float32)
    segments, info = model.transcribe(pcm, language="ar", beam_size=5)
    segs = [dict(start=float(s.start), end=float(s.end), text=s.text.strip(),
                 words=len(s.text.split())) for s in segments]
    # the cleanest 12 s: the longest segment, kept whole, away from the music at the head
    best = max(segs, key=lambda s: s["words"]) if segs else None
    if best is None:
        start, text = 12.0, ""
    else:
        start = max(0.0, min(best["start"] - 1.0, 48.0))
        text = " ".join(s["text"] for s in segs
                        if s["start"] >= start - 0.4 and s["end"] <= start + 13.0) or best["text"]
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-t", "12",
         "-i", str(out / "ref60.wav"), "-ac", "1", "-ar", str(SR),
         "-af", "loudnorm=I=-18.9:TP=-1.5:LRA=11", str(out / "ref12.wav")])
    run(["ffmpeg", "-v", "error", "-y", "-ss", "0", "-t", "20", "-i", str(out / "ref60.wav"),
         "-ac", "1", "-ar", str(SR), str(out / "ref20.wav")])
    meta = dict(source=a.url, source_seconds=round(dur, 2), ref12_start=round(start, 2),
                ref12_text=text, whisper=a.whisper, segments=segs)
    (out / "ref.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("source_seconds", "ref12_start", "ref12_text")},
                     ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- models


def _accepted(fn, wanted: dict) -> dict:
    """Only the keywords this installed version actually takes: the API moves between releases."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return wanted
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return wanted
    return {k: v for k, v in wanted.items() if k in params}


def _call(fn, wanted: dict):
    """Call it, and drop whichever keyword this build rejects, until one shape fits."""
    kw = dict(wanted)
    for _ in range(len(kw) + 1):
        try:
            return fn(**kw)
        except TypeError as exc:
            bad = re.search(r"unexpected keyword argument '([\w]+)'", str(exc))
            if not bad or bad.group(1) not in kw:
                raise
            kw.pop(bad.group(1))
    raise RuntimeError(f"no accepted call shape: {inspect.signature(fn)}")


def _voxcpm(ref: str, ref_text: str):
    from voxcpm import VoxCPM
    m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    wanted = dict(text=TEXT, reference_wav_path=ref, cfg_value=2.0, inference_timesteps=10, seed=42)
    if ref_text:
        wanted.update(prompt_wav_path=ref, prompt_text=ref_text)
    wav = _call(m.generate, _accepted(m.generate, wanted))
    return np.asarray(wav, dtype=np.float32).reshape(-1), int(getattr(m.tts_model, "sample_rate", 48000))


def _f5(ref: str, ref_text: str):
    from f5_tts.api import F5TTS
    f5 = F5TTS(model="F5TTS_v1_Base", device="cpu")
    wav, sr, _ = f5.infer(ref_file=ref, ref_text=ref_text, gen_text=TEXT,
                          nfe_step=16, cfg_strength=2.0, seed=42)
    return np.asarray(wav, dtype=np.float32).reshape(-1), int(sr)


def _habibi(ref: str, ref_text: str):
    from f5_tts.api import F5TTS
    f5 = F5TTS(model="F5TTS_v1_Base", ckpt_file=os.environ["HABIBI_CKPT"],
               vocab_file=os.environ["HABIBI_VOCAB"], device="cpu")
    wav, sr, _ = f5.infer(ref_file=ref, ref_text=ref_text, gen_text=TEXT,
                          nfe_step=16, cfg_strength=2.0, seed=42)
    return np.asarray(wav, dtype=np.float32).reshape(-1), int(sr)


def _masrihiggs(ref: str, ref_text: str):
    repo = os.environ["MASRI_DIR"]
    sys.path.insert(0, os.path.join(repo, "serving"))
    os.environ.setdefault("MODEL_DIR", repo)
    os.environ.setdefault("REFS_DIR", os.path.join(repo, "serving", "refs"))
    import serve_openai as S                      # loads the model at import time
    pcm = b"".join(S.synth_pcm(TEXT, "noselleel"))
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0, int(S.SR)


def _xtts(ref: str, ref_text: str):
    os.environ["COQUI_TOS_AGREED"] = "1"          # the licence prompt reads stdin and would hang
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
    wav = tts.tts(text=TEXT, speaker_wav=ref, language="ar")
    return np.asarray(wav, dtype=np.float32).reshape(-1), 24000


DISPATCH = dict(voxcpm=_voxcpm, f5=_f5, habibi=_habibi, masrihiggs=_masrihiggs, xtts=_xtts)


def cmd_render(a) -> int:
    meta = MODELS[a.model]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref_text = ""
    if a.ref_json and os.path.exists(a.ref_json):
        ref_text = json.loads(Path(a.ref_json).read_text(encoding="utf-8")).get("ref12_text", "")
    rec = dict(model=a.model, family=meta["family"], label=meta["label"],
               licence=meta["licence"], params=meta["params"], note=meta["note"], text=TEXT)
    started = time.time()
    try:
        audio, sr = DISPATCH[a.model](a.ref, ref_text)
        wall = time.time() - started
        audio = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
        dur = len(audio) / float(sr)
        raw = str(out / f"{a.model}-raw.wav")
        with wave.open(raw, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(sr))
            w.writeframes((audio * 32767).astype("<i2").tobytes())
        to_wav(raw, str(out / f"{a.model}.wav"))
        rec.update(ok=True, sample_rate=int(sr), audio_seconds=round(dur, 2),
                   wall_seconds=round(wall, 1), rtf=round(wall / dur, 2) if dur else None,
                   peak_dbfs=round(dbfs(np.max(np.abs(audio))), 2),
                   rms_dbfs=round(dbfs(np.sqrt(np.mean(audio ** 2))), 2),
                   max_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    except Exception as exc:                                    # a failed model must not stop the rest
        rec.update(ok=False, wall_seconds=round(time.time() - started, 1),
                   error=f"{type(exc).__name__}: {exc}"[:400],
                   traceback=traceback.format_exc()[-1200:])
    (out / f"{a.model}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(json.dumps({k: rec.get(k) for k in ("model", "ok", "audio_seconds", "wall_seconds",
                                              "rtf", "peak_dbfs", "max_rss_mb", "error")},
                     ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- merge


def say(text: str, dst: str) -> str:
    mp3 = dst + ".mp3"
    run(["edge-tts", "--voice", LABEL_VOICE, "--text", text, "--write-media", mp3])
    return to_wav(mp3, dst)


def cmd_merge(a) -> int:
    work = Path(a.dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pieces: list[str] = []
    rows: list[dict] = []

    def add(label: str, wav_path: str, spoken: bool = True):
        if spoken:
            pieces.append(say(label, str(out / f"label-{len(pieces):02d}.wav")))
        pieces.append(to_wav(wav_path, str(out / f"clip-{len(pieces):02d}.wav"), level=True))

    if a.ref and os.path.exists(a.ref):
        add("المرجع. الصوت الأصلي من الحلقة المنشورة. اسمع طبقة الصوت دي كويس قبل اللي بعده.",
            a.ref)
        rows.append(dict(order=0, model="المرجع الأصلي", licence="-", params="-",
                         audio_seconds=20.0, wall_seconds=None, rtf=None, peak_dbfs=None))

    recs = {}
    for p in work.rglob("*.json"):
        if p.name in ("ref.json", "clone-strong.json"):
            continue
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(r, dict) and r.get("model") in MODELS:
            recs.setdefault(r["model"], r)

    for i, m in enumerate(ORDER, start=1):
        r = recs.get(m)
        if not r:
            rows.append(dict(order=i, model=MODELS[m]["family"], licence=MODELS[m]["licence"],
                             params=MODELS[m]["params"], audio_seconds=None, wall_seconds=None,
                             rtf=None, peak_dbfs=None, ok=False, error="لم يرجع أي ناتج"))
            continue
        if not r.get("ok"):
            rows.append(dict(order=i, model=r["family"], licence=r["licence"], params=r["params"],
                             audio_seconds=None, wall_seconds=r.get("wall_seconds"), rtf=None,
                             peak_dbfs=None, ok=False, error=r.get("error")))
            continue
        clip = next(iter(work.rglob(f"{m}.wav")), None)
        if clip is None:
            rows.append(dict(order=i, model=r["family"], licence=r["licence"], params=r["params"],
                             audio_seconds=r.get("audio_seconds"), wall_seconds=r.get("wall_seconds"),
                             rtf=r.get("rtf"), peak_dbfs=r.get("peak_dbfs"), ok=False,
                             error="الصوت مش موجود"))
            continue
        add(f"اختبار {i}. {r['label']}.", str(clip))
        rows.append(dict(order=i, model=r["family"], licence=r["licence"], params=r["params"],
                         audio_seconds=r.get("audio_seconds"), wall_seconds=r.get("wall_seconds"),
                         rtf=r.get("rtf"), peak_dbfs=r.get("peak_dbfs"),
                         max_rss_mb=r.get("max_rss_mb"), ok=True))

    listing = out / "list.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in pieces), encoding="utf-8")
    mp3 = out / "clone-strong.mp3"
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-ac", "1", "-ar", str(SR), "-c:a", "libmp3lame", "-b:a", "64k", str(mp3)])
    total = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                       "-of", "csv=p=0", str(mp3)], capture_output=True, text=True).stdout.strip())
    summary = dict(file=mp3.name, seconds=round(total, 1), rows=rows)
    (out / "clone-strong.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    print(f"{mp3}  {total/60:.2f} min")
    for r in rows:
        print(r)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("ref")
    r.add_argument("--url", required=True)
    r.add_argument("--out", default="ref")
    r.add_argument("--whisper", default="medium")
    r.set_defaults(func=cmd_ref)

    p = sub.add_parser("render")
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--ref", required=True)
    p.add_argument("--ref-json", default="")
    p.add_argument("--out", default="out")
    p.set_defaults(func=cmd_render)

    g = sub.add_parser("merge")
    g.add_argument("--dir", default="artifacts")
    g.add_argument("--ref", default="")
    g.add_argument("--out", default="clone-strong")
    g.set_defaults(func=cmd_merge)

    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
