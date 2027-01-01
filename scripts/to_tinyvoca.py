#!/usr/bin/env python3
"""Turn our manifest into the rows tiny-voca's trainer reads.

    python scripts/to_tinyvoca.py --manifest data_legal/manifest.csv --out tv_data

tiny-voca's prepare wants parquet (or jsonl) rows with a stable id, the text, a voice id that is
listed in the config's speakers, and the audio itself. This writes train/validation parquet, a
config.json naming our voices, and prints how many hours each voice contributes so a voice that is
too small to learn can be dropped before training rather than after.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data_legal/manifest.csv")
    ap.add_argument("--out", default="tv_data")
    ap.add_argument("--eval-share", type=float, default=0.02)
    ap.add_argument("--min-minutes", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--size", default="small", choices=("small", "medium", "large"),
                    help="acoustic model width; the repo's knobs, not a code change")
    ap.add_argument("--only-register", action="append", default=[], choices=("colloquial", "neutral", "msa"),
                    help="keep only these registers; needs a manifest from scripts/dialect_tag.py. "
                         "The final training stage runs on --only-register colloquial, because FLEURS is "
                         "MSA text read by Egyptian speakers and a podcast voice must not learn that register")
    ap.add_argument("--only-dialect", action="append", default=[],
                    help="keep only these dialect labels (cairene, saidi, ...); same tagged manifest")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8"), delimiter="|"))
    for flag, column, wanted in (("--only-register", "register", args.only_register),
                                 ("--only-dialect", "dialect", args.only_dialect)):
        if not wanted:
            continue
        if rows and column not in rows[0]:
            raise SystemExit(f"{flag} needs a '{column}' column: run scripts/dialect_tag.py on the manifest first")
        before = len(rows)
        rows = [r for r in rows if r.get(column) in wanted]
        print(f"{flag} {'/'.join(wanted)}: {len(rows)} of {before} clips "
              f"({sum(float(r['seconds']) for r in rows)/3600:.2f} h)")
        if not rows:
            raise SystemExit(f"{flag} {'/'.join(wanted)} matched nothing")
    hours = defaultdict(float)
    for r in rows:
        hours[r["speaker"]] += float(r["seconds"])
    keep = {s for s, sec in hours.items() if sec >= args.min_minutes * 60}
    rows = [r for r in rows if r["speaker"] in keep]
    print(f"{len(rows)} clips, {len(keep)} voices kept of {len(hours)}")

    random.Random(args.seed).shuffle(rows)
    cut = max(1, int(len(rows) * args.eval_share))
    split_of = {}
    for i, r in enumerate(rows):
        split_of[id(r)] = "validation" if i < cut else "train"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    buckets = defaultdict(list)
    for r in rows:
        buckets[split_of[id(r)]].append(dict(
            id=f"{Path(r['file']).stem}",
            text=r["text"],
            voice_id=r["speaker"],
            split=split_of[id(r)],
            audio={"bytes": Path(r["file"]).read_bytes()},
            origin=r["source"],
            source_license=r["licence"],
            source_url=f"https://huggingface.co/{'facebook/omnilingual-asr-corpus' if r['source']=='omnilingual' else 'google/fleurs'}",
        ))

    for split, items in buckets.items():
        table = pa.Table.from_pylist(items)
        pq.write_table(table, out / f"{split}.parquet", compression="zstd")
        print(split, len(items), "rows ->", out / f"{split}.parquet")

    # the same pipeline at three widths, so the comparison is one variable
    sizes = {
        "small":  dict(channels=192, heads=4, feedforward=640, encoder_layers=4, prosody_layers=2, acoustic_layers=5),
        "medium": dict(channels=256, heads=4, feedforward=768, encoder_layers=5, prosody_layers=3, acoustic_layers=6),
        "large":  dict(channels=320, heads=4, feedforward=1024, encoder_layers=6, prosody_layers=3, acoustic_layers=7),
    }
    config = dict(speakers=sorted(keep), **sizes[args.size])
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    report = {s: round(hours[s] / 3600, 2) for s in sorted(keep, key=lambda s: -hours[s])}
    (out / "voices.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    print("size:", args.size, sizes[args.size])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
