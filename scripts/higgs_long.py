#!/usr/bin/env python3
"""Masri-Higgs on a stretch of the episode, one chunk per process, measured end to end.

    python scripts/higgs_long.py run   --text-file seg.txt --lexicon lexicon/tashkeel-eg.tsv --out out
    python scripts/higgs_long.py chunk --chunk-file out/c-000.txt --out out --index 0
    python scripts/higgs_long.py asr   --out out --whisper large-v3

The 4 B checkpoint sits at about 15.3 GB of a 16 GB runner, and its memory grows with every frame
it generates in a session. So each chunk is rendered by a fresh process that exits as soon as its
wav is written: the model is paid for again, the runner survives.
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


def split_chunks(text: str, chars: int) -> list[str]:
    """Cut on sentence ends, then pack sentences until a chunk is about `chars` long."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!؟?])\s+", text.strip()) if s.strip()]
    chunks, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) > chars:
            chunks.append(cur.strip())
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur.strip())
    return chunks


def load_engine():
    repo = os.environ["MASRI_DIR"]
    sys.path.insert(0, os.path.join(repo, "serving"))
    os.environ.setdefault("MODEL_DIR", repo)
    os.environ.setdefault("REFS_DIR", os.path.join(repo, "serving", "refs"))
    import serve_openai as S
    orig = S.gen_raw

    def capped(*a, **kw):
        kw.setdefault("max_frames", int(os.environ.get("HIGGS_MAX_FRAMES", "320")))
        return orig(*a, **kw)

    S.gen_raw = capped
    return S


def write_wav(audio: np.ndarray, sr: int, path: Path) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def cmd_bulk(a) -> int:
    """Render a slice of chunks in one process: one model load, one take each.

    The runner pool gives us a handful of concurrent jobs, not two hundred. Loading a 15 GB model
    once and then rendering thirty chunks beats thirty jobs that each pay the load again.
    """
    out = Path(a.out)
    files = sorted(out.glob("c-*.txt"))
    lo = a.index_from
    hi = len(files) if a.index_to < 0 else a.index_to
    files = files[lo:hi]
    if not files:
        print("nothing in this slice")
        return 0
    t0 = time.time()
    S = load_engine()
    load = time.time() - t0
    recs = []
    for f in files:
        idx = int(f.stem.split("-")[-1])
        text = f.read_text(encoding="utf-8").strip()
        t1 = time.time()
        pcm = b"".join(S.synth_pcm(text, os.environ.get("HIGGS_VOICE", "noselleel")))
        gen = time.time() - t1
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        dur = len(audio) / float(S.SR)
        write_wav(audio, int(S.SR), out / f"chunk-{idx:03d}.wav")
        rec = dict(index=idx, audio_seconds=round(dur, 2), wall_seconds=round(gen, 1),
                   load_seconds=round(load, 1) if not recs else 0.0,
                   rtf=round(gen / dur, 2) if dur else None,
                   max_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        (out / f"chunk-{idx:03d}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        recs.append(rec)
        print(json.dumps(rec), flush=True)
        del audio, pcm
    print(f"slice {lo}-{hi-1}: {len(recs)} chunks, load {load:.0f}s, "
          f"render {sum(r['wall_seconds'] for r in recs):.0f}s", flush=True)
    return 0


def cmd_chunk(a) -> int:
    out = Path(a.out)
    text = Path(a.chunk_file).read_text(encoding="utf-8").strip()
    t0 = time.time()
    S = load_engine()
    load = time.time() - t0
    takes = getattr(a, "takes", 1)
    recs = []
    for k in range(1, takes + 1):
        t1 = time.time()
        pcm = b"".join(S.synth_pcm(text, os.environ.get("HIGGS_VOICE", "noselleel")))
        gen = time.time() - t1
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        dur = len(audio) / float(S.SR)
        # one take keeps the old name; several takes are numbered so the audit can pick between
        # them: the same text rendered twice does not fail in the same place
        name = (f"chunk-{a.index:03d}.wav" if takes == 1
                else f"chunk-{a.index:03d}-take{k}.wav")
        write_wav(audio, int(S.SR), out / name)
        rec = dict(index=a.index, take=k, file=name, audio_seconds=round(dur, 2),
                   wall_seconds=round(gen, 1), load_seconds=round(load, 1) if k == 1 else 0.0,
                   rtf=round(gen / dur, 2) if dur else None,
                   peak_dbfs=round(20 * np.log10(max(float(np.max(np.abs(audio))), 1e-9)), 2),
                   max_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        recs.append(rec)
        print(json.dumps(rec), flush=True)
    if takes == 1:
        (out / f"chunk-{a.index:03d}.json").write_text(json.dumps(recs[0], indent=1),
                                                      encoding="utf-8")
    else:
        (out / f"takes-{a.index:03d}.json").write_text(json.dumps(recs, indent=1),
                                                       encoding="utf-8")
    return 0


def cmd_prep(a) -> int:
    """Split the text into chunk files and write how many there are. No model, no memory."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = Path(a.text_file).read_text(encoding="utf-8")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from masry_voice.text import normalize
    text = normalize(text)               # ١٩٣١ read as «١٩٣٣» until it is written in words
    if a.lexicon:
        from apply_lexicon import apply as apply_lex, load as load_lex
        text = apply_lex(text, load_lex(a.lexicon))
    text = " ".join(text.split())
    (out / "text.txt").write_text(text, encoding="utf-8")
    chunks = split_chunks(text, a.chunk_chars)
    for i, ch in enumerate(chunks):
        (out / f"c-{i:03d}.txt").write_text(ch, encoding="utf-8")
    (out / "count.json").write_text(json.dumps({"chunks": len(chunks)}), encoding="utf-8")
    print(json.dumps({"chunks": len(chunks), "words": len(words_of(text))}, ensure_ascii=False))
    return 0


def cmd_run(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = Path(a.text_file).read_text(encoding="utf-8") if a.text_file else ""
    if not text:
        raise SystemExit("run needs --text-file")
    if a.lexicon:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from apply_lexicon import apply as apply_lex, load as load_lex
        text = apply_lex(text, load_lex(a.lexicon))
    text = " ".join(text.split())
    (out / "text.txt").write_text(text, encoding="utf-8")

    chunks = split_chunks(text, a.chunk_chars)
    print(f"{len(words_of(text))} words in {len(chunks)} chunks", flush=True)
    started = time.time()
    for i, ch in enumerate(chunks):
        (out / f"c-{i:03d}.txt").write_text(ch, encoding="utf-8")
        run([sys.executable, os.path.abspath(__file__), "chunk", "--chunk-file",
             str(out / f"c-{i:03d}.txt"), "--out", str(out), "--index", str(i)])
    total = time.time() - started

    listing = out / "chunks.txt"
    listing.write_text("".join(f"file '{out / f'chunk-{i:03d}.wav'}'\n" for i in range(len(chunks))),
                       encoding="utf-8")
    joined = out / "higgs-long.wav"
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-ac", "1", "-ar", str(SR), str(joined)])
    run(["ffmpeg", "-v", "error", "-y", "-i", str(joined), "-ac", "1", "-ar", str(SR),
         "-c:a", "libmp3lame", "-b:a", "96k", str(out / "higgs-long.mp3")])
    dur = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "csv=p=0", str(joined)], capture_output=True, text=True).stdout.strip())

    proc = subprocess.run([sys.executable, os.path.abspath(__file__), "asr",
                           "--out", str(out), "--whisper", a.whisper],
                          capture_output=True, text=True, check=True)
    heard = json.loads(proc.stdout.strip().splitlines()[-1])["heard"]
    (out / "heard.txt").write_text(heard, encoding="utf-8")

    rec = dict(chunks=len(chunks), input_words=len(words_of(text)), heard_words=len(words_of(heard)),
               audio_seconds=round(dur, 1), wall_seconds=round(total, 1),
               rtf=round(total / dur, 2) if dur else None,
               text_match=round(difflib.SequenceMatcher(None, words_of(text), words_of(heard)).ratio(), 3),
               whisper=a.whisper, lexicon=a.lexicon or "none",
               first_words_in=text[:90], first_words_out=heard[:90])
    (out / "higgs-long.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return 0


def cmd_asr(a) -> int:
    from faster_whisper import WhisperModel
    wm = WhisperModel(a.whisper, device="cpu", compute_type="int8")
    segs, _ = wm.transcribe(pcm_of(str(Path(a.out) / "higgs-long.wav")), language="ar",
                            beam_size=5, vad_filter=True)
    print(json.dumps({"heard": " ".join(s.text.strip() for s in segs).strip()}, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--text-file", required=True)
    r.add_argument("--lexicon", default="")
    r.add_argument("--out", default="out")
    r.add_argument("--chunk-chars", type=int, default=420)
    r.add_argument("--whisper", default="large-v3")
    p2 = sub.add_parser("prep")
    p2.add_argument("--text-file", required=True)
    p2.add_argument("--lexicon", default="")
    p2.add_argument("--out", default="out")
    p2.add_argument("--chunk-chars", type=int, default=420)
    b = sub.add_parser("bulk")
    b.add_argument("--out", default="out")
    b.add_argument("--index-from", type=int, required=True)
    b.add_argument("--index-to", type=int, default=-1)

    c = sub.add_parser("chunk")
    c.add_argument("--chunk-file", required=True)
    c.add_argument("--out", default="out")
    c.add_argument("--index", type=int, required=True)
    c.add_argument("--takes", type=int, default=1,
                   help="render the same chunk this many times so the audit can pick the cleanest")
    s = sub.add_parser("asr")
    s.add_argument("--out", default="out")
    s.add_argument("--whisper", default="large-v3")
    a = ap.parse_args()
    return {"prep": cmd_prep, "run": cmd_run, "chunk": cmd_chunk, "bulk": cmd_bulk,
            "asr": cmd_asr}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
