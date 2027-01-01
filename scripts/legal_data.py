#!/usr/bin/env python3
"""Assemble open-licence Egyptian Arabic speech into one manifest.

    python scripts/legal_data.py --out data_legal --source omnilingual --source fleurs

Only sources whose licence allows commercial use are wired in here, and each keeps its own
note in LICENSES-voice-data.md. Nothing rendered by a commercial TTS is used, and nothing
scraped from a platform.

  omnilingual  facebook/omnilingual-asr-corpus  arz_Arab  CC-BY-4.0  spontaneous answers, speaker ids
  fleurs       google/fleurs                    ar_eg     CC-BY-4.0  read sentences, no speaker ids

Every clip becomes 24 kHz mono. The report says how many hours each source and each speaker
gave, because choosing a speaker should be a measurement rather than a guess.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

SR = 24000
ARABIC = re.compile(r"[\u0600-\u06FF]")
TAGS = re.compile(r"<[^>]+>")

SOURCES = {
    "omnilingual": dict(repo="facebook/omnilingual-asr-corpus", config="arz_Arab",
                        splits=("train",), licence="CC-BY-4.0",
                        text="raw_text", speaker="speaker_id"),
    "fleurs": dict(repo="google/fleurs", config="ar_eg",
                   splits=("train", "validation", "test"), licence="CC-BY-4.0",
                   text="transcription", speaker=None),
}


def clean(text: str) -> str:
    text = TAGS.sub(" ", text or "")
    text = re.sub(r"[^\u0600-\u06FF\s،.؟!0-9٠-٩]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def arabic_words(text: str) -> int:
    return len([w for w in text.split() if ARABIC.search(w)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_legal")
    ap.add_argument("--source", action="append", choices=sorted(SOURCES))
    ap.add_argument("--min-seconds", type=float, default=1.5)
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--min-words", type=int, default=3)
    args = ap.parse_args()

    import soundfile as sf
    import soxr
    from datasets import Audio, load_dataset

    out = Path(args.out)
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    rows, skipped = [], 0

    for name in args.source or sorted(SOURCES):
        cfg = SOURCES[name]
        for split in cfg["splits"]:
            ds = load_dataset(cfg["repo"], cfg["config"], split=split)
            # decode ourselves: datasets' torch backend needs torchcodec and its own ffmpeg
            ds = ds.cast_column("audio", Audio(decode=False))
            print(f"{name}/{split}: {len(ds)} rows", flush=True)
            for i, row in enumerate(ds):
                audio = row["audio"]
                raw = audio.get("bytes") or open(audio["path"], "rb").read()
                arr, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                if getattr(arr, "ndim", 1) > 1:            # some corpora ship stereo
                    arr = arr.mean(axis=1)
                if sr != SR:
                    arr, sr = soxr.resample(arr, sr, SR), SR
                seconds = len(arr) / sr
                text = clean(row.get(cfg["text"], ""))
                if not (args.min_seconds <= seconds <= args.max_seconds) or arabic_words(text) < args.min_words:
                    skipped += 1
                    continue
                speaker = str(row.get(cfg["speaker"])) if cfg["speaker"] else name
                clip = f"{name}-{split}-{i:05d}.wav"
                path = out / "wavs" / clip
                sf.write(path, arr, sr, subtype="PCM_16")
                rows.append(dict(file=str(path.resolve()), text=text, speaker=speaker,
                                 seconds=round(seconds, 2), source=name, licence=cfg["licence"],
                                 split=split))

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "text", "speaker", "seconds", "source", "licence", "split"],
                           delimiter="|")
        w.writeheader()
        w.writerows(rows)

    per_source, per_speaker = defaultdict(float), defaultdict(float)
    for r in rows:
        per_source[r["source"]] += r["seconds"]
        per_speaker[r["speaker"]] += r["seconds"]
    top = sorted(per_speaker.items(), key=lambda kv: -kv[1])[:15]
    report = dict(
        clips=len(rows), skipped=skipped,
        hours_total=round(sum(per_source.values()) / 3600, 2),
        hours_by_source={k: round(v / 3600, 2) for k, v in per_source.items()},
        speakers=len(per_speaker),
        top_speakers=[dict(speaker=k, hours=round(v / 3600, 2)) for k, v in top],
        licences={name: SOURCES[name]["licence"] for name in (args.source or SOURCES)},
    )
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
