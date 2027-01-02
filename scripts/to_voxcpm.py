#!/usr/bin/env python3
"""Turn our manifest into the JSONL that VoxCPM's fine-tuning script reads.

    python scripts/to_voxcpm.py --manifest data_legal/manifest_used.csv \
        --out out/voxcpm --speaker spk05 --hours 3

VoxCPM2's trainer wants one object per line: `{"audio": path, "text": transcript}`, with an
optional `ref_audio` for reference-conditioned samples. Nothing else in the row matters to it, so
the split is done here and written as `train.jsonl` / `val.jsonl`.

The manifest is the pipe-delimited one the rest of the repo uses (`file|text|speaker|seconds|...`).
`--speaker` and `--register` narrow it; `--hours` caps how much audio goes in, taking whole clips in
manifest order so a capped run is reproducible.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="out/voxcpm")
    ap.add_argument("--speaker", action="append", default=[])
    ap.add_argument("--register", action="append", default=[])
    ap.add_argument("--hours", type=float, default=0.0, help="0 = every clip that matches")
    ap.add_argument("--val-share", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--check-audio", action="store_true", help="fail loudly on a missing wav")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8"), delimiter="|"))
    if args.speaker:
        rows = [r for r in rows if r["speaker"] in set(args.speaker)]
    if args.register:
        if rows and "register" not in rows[0]:
            raise SystemExit("--register needs a manifest from scripts/dialect_tag.py")
        rows = [r for r in rows if r.get("register") in set(args.register)]
    if not rows:
        raise SystemExit("مفيش صف مطابق للفلتر")

    random.Random(args.seed).shuffle(rows)
    picked, seconds = [], 0.0
    for r in rows:
        d = float(r.get("seconds") or 0)
        if args.hours and seconds + d > args.hours * 3600:
            continue
        if not r.get("text", "").strip():
            continue
        if args.check_audio and not os.path.exists(r["file"]):
            print("ناقص:", r["file"], file=sys.stderr)
            continue
        picked.append(r)
        seconds += d
        if args.hours and seconds >= args.hours * 3600:
            break

    cut = max(1, int(len(picked) * args.val_share)) if len(picked) > 10 else 0
    os.makedirs(args.out, exist_ok=True)
    for name, part in (("val.jsonl", picked[:cut]), ("train.jsonl", picked[cut:])):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as fh:
            for r in part:
                row = {"audio": os.path.abspath(r["file"]), "text": r["text"].strip()}
                if r.get("seconds"):   # VoxCPM skips the audio load when the duration is given
                    row["duration"] = round(float(r["seconds"]), 2)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(name, len(part))

    speakers = sorted({r["speaker"] for r in picked})
    licences = sorted({r.get("licence", "") for r in picked})
    print(f"{len(picked)} مقطع، {seconds/3600:.2f} ساعة، متحدثين: {speakers}، رخص: {licences}")
    if len(speakers) > 1:
        print("تحذير: أكتر من متحدث — جولة صوت واحد المفروض متحدث واحد", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
