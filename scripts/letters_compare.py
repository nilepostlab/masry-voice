#!/usr/bin/env python3
"""One sentence, four ways, so the emphatic letters can be judged by ear and by ASR.

    python scripts/letters_compare.py render --engine higgs  --variant plain    --out out
    python scripts/letters_compare.py render --engine voxcpm --variant plain    --out out
    python scripts/letters_compare.py merge  --dir artifacts --out cmp

Every render is transcribed with whisper large-v3, because the smaller models mishear ض and ظ
themselves and would make the model look worse than it is.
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

VARIANTS = {
    "plain": "ضرب الظابط ضربة قاضية.",
    "tashkeel": "ضَرَبَ الظَّابِط ضَرْبَةً قَاضِيَة.",
    "emphatic": "ظرب الظابط ظربة قاظية.",
}
ENGINES = {"higgs": "Higgs 4B المصري", "voxcpm": "VoxCPM2"}


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def pcm_of(path: str, rate: int = 16000) -> np.ndarray:
    return np.frombuffer(run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le",
                              "-ac", "1", "-ar", str(rate), "-"],
                             capture_output=True).stdout, dtype=np.float32)


def to_wav(src, dst, level=False):
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-ac", "1", "-ar", str(SR)]
    if level:
        cmd += ["-af", "loudnorm=I=-18.9:TP=-1.5:LRA=11"]
    run(cmd + [dst])
    return dst


def asr(wav: str, whisper: str) -> str:
    from faster_whisper import WhisperModel
    wm = WhisperModel(whisper, device="cpu", compute_type="int8")
    segs, _ = wm.transcribe(pcm_of(wav), language="ar", beam_size=5)
    return " ".join(x.text.strip() for x in segs).strip()


def render(engine: str, variant: str, out: Path, whisper: str) -> None:
    text = VARIANTS[variant]
    t0 = time.time()
    if engine == "higgs":
        repo = os.environ["MASRI_DIR"]
        sys.path.insert(0, os.path.join(repo, "serving"))
        os.environ.setdefault("MODEL_DIR", repo)
        os.environ.setdefault("REFS_DIR", os.path.join(repo, "serving", "refs"))
        import serve_openai as S
        orig = S.gen_raw

        def capped(*a, **kw):
            kw.setdefault("max_frames", 320)
            return orig(*a, **kw)

        S.gen_raw = capped
        load = time.time() - t0
        t1 = time.time()
        pcm = b"".join(S.synth_pcm(text, "noselleel"))
        gen = time.time() - t1
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        sr = int(S.SR)
    else:
        from voxcpm import VoxCPM
        m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
        load = time.time() - t0
        t1 = time.time()
        kw = dict(text=text, reference_wav_path=os.environ["REF12"], cfg_value=2.0,
                  inference_timesteps=10, seed=42)
        if os.environ.get("REF_TEXT"):
            kw.update(prompt_wav_path=os.environ["REF12"], prompt_text=os.environ["REF_TEXT"])
        for _ in range(4):
            try:
                audio = np.asarray(m.generate(**kw), dtype=np.float32).reshape(-1)
                break
            except TypeError as exc:
                bad = str(exc).split("'")
                key = bad[1] if len(bad) > 1 else ""
                if key in kw:
                    kw.pop(key)
                else:
                    raise
        gen = time.time() - t1
        audio = np.clip(audio, -1, 1)
        sr = int(getattr(m.tts_model, "sample_rate", 48000))

    dur = len(audio) / float(sr)
    raw = out / f"{engine}-{variant}.wav"
    with wave.open(str(raw), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    # a fresh process for the transcript: large-v3 plus a 15 GB model does not fit in 16 GB
    proc = subprocess.run([sys.executable, os.path.abspath(__file__), "asr",
                           "--wav", str(raw), "--whisper", whisper],
                          capture_output=True, text=True, check=True)
    heard = json.loads(proc.stdout.strip().splitlines()[-1])["heard"]
    rec = dict(engine=engine, variant=variant, text=text, heard=heard,
               audio_seconds=round(dur, 2), wall_seconds=round(gen, 1),
               load_seconds=round(load, 1), rtf=round(gen / dur, 2) if dur else None,
               peak_dbfs=round(20 * np.log10(max(float(np.max(np.abs(audio))), 1e-9)), 2),
               max_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
               whisper=whisper)
    (out / f"{engine}-{variant}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("engine", "variant", "audio_seconds", "rtf",
                                          "max_rss_mb", "heard")}, ensure_ascii=False), flush=True)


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
        if isinstance(d, dict) and d.get("variant"):
            recs[(d["engine"], d["variant"])] = d
    clips = {p.stem: str(p) for p in directory.rglob("*.wav")}

    order = [("higgs", "plain", "هجز، الجملة زي ما هي"),
             ("higgs", "tashkeel", "هجز، الجملة مشكّلة كاملة"),
             ("higgs", "emphatic", "هجز، الجملة مكتوبة بظ بدل ض"),
             ("voxcpm", "plain", "فوكس سي بي إم، الجملة زي ما هي")]
    pieces, rows = [], []
    for i, (engine, variant, label) in enumerate(order):
        src = clips.get(f"{engine}-{variant}")
        if not src:
            rows.append(dict(label=label, ok=False))
            continue
        pieces.append(say(label, str(out / f"l-{i:02d}.wav")))
        pieces.append(to_wav(src, str(out / f"c-{i:02d}.wav"), level=True))
        r = recs.get((engine, variant), {})
        rows.append(dict(label=label, ok=True, audio_seconds=r.get("audio_seconds"),
                         rtf=r.get("rtf"), max_rss_mb=r.get("max_rss_mb"),
                         heard=r.get("heard"), text=r.get("text")))
    listing = out / "list.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in pieces), encoding="utf-8")
    mp3 = out / "letters-compare.mp3"
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-ac", "1", "-ar", str(SR), "-c:a", "libmp3lame", "-b:a", "64k", str(mp3)])
    (out / "letters-compare.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    print(mp3)
    for r in rows:
        print(r)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--engine", required=True, choices=sorted(ENGINES))
    r.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    r.add_argument("--out", default="out")
    r.add_argument("--whisper", default="large-v3")
    m = sub.add_parser("merge")
    m.add_argument("--dir", default="artifacts")
    m.add_argument("--out", default="cmp")
    s2 = sub.add_parser("asr")
    s2.add_argument("--wav", required=True)
    s2.add_argument("--whisper", default="large-v3")
    a = ap.parse_args()
    if a.cmd == "asr":
        print(json.dumps({"heard": asr(a.wav, a.whisper)}, ensure_ascii=False))
        return 0
    if a.cmd == "render":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        render(a.engine, a.variant, out, a.whisper)
        return 0
    return merge(Path(a.dir), Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())
