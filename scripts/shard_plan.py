#!/usr/bin/env python3
"""Cut an episode script into N equal shards, on sentence boundaries.

    python scripts/shard_plan.py examples/bench-74min.txt --shards 20 --out plan

Rendering an episode on one CPU runner is thirteen hours; the same work spread over twenty
runners is forty minutes each. The shards are contiguous and equal in sentence count, so the merge
is a concatenation in order and nothing has to be re-sorted.
"""
from __future__ import annotations

import argparse
import json
import os
import re


def sentences(text: str) -> list:
    keep = []
    for line in text.splitlines():
        bare = line.strip()
        if not bare or bare.startswith("#") or bare.startswith("["):
            continue
        keep.extend(s.strip() for s in re.split(r"(?<=[.!؟?])\s+", bare) if s.strip())
    return keep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--shards", type=int, default=20)
    ap.add_argument("--out", default="plan")
    args = ap.parse_args()

    text = open(args.script, encoding="utf-8").read()
    parts = sentences(text)
    if not parts:
        raise SystemExit(f"{args.script} has no narration in it")
    os.makedirs(args.out, exist_ok=True)

    n = max(1, min(args.shards, len(parts)))
    size = len(parts) / n
    plan = {"script": os.path.basename(args.script), "shards": n,
            "total_sentences": len(parts), "total_chars": sum(len(p) for p in parts), "items": []}
    for i in range(n):
        lo, hi = int(round(i * size)), int(round((i + 1) * size))
        chunk = parts[lo:hi]
        if not chunk:
            continue
        path = os.path.join(args.out, f"shard-{i:02d}.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(chunk) + "\n")
        plan["items"].append({"shard": i, "sentences": len(chunk),
                              "chars": sum(len(p) for p in chunk), "file": os.path.basename(path)})
    with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as fh:
        json.dump(plan, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in plan.items() if k != "items"}, indent=1, ensure_ascii=False))
    print("shards:", ", ".join(f"{it['shard']}:{it['sentences']}" for it in plan["items"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
