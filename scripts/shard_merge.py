#!/usr/bin/env python3
"""Put the shards back in order and write the master.

    python scripts/shard_merge.py artifacts --plan plan/plan.json --out out

The merge is the part that has to be right: a shard that arrived late, or arrived twice, or did
not arrive at all, would otherwise turn into an episode with a hole in the middle. So the plan is
the authority, every shard is looked for by name, and a missing one is an error, not a gap.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

SR = 24000
GAP_S = 0.350


def find(root: str, name: str) -> str | None:
    for base, _, files in os.walk(root):
        if name in files:
            return os.path.join(base, name)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts")
    ap.add_argument("--plan", default="plan/plan.json")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    plan = json.load(open(args.plan, encoding="utf-8"))
    import soundfile as sf

    pieces, missing, durations = [], [], []
    gap = np.zeros(int(SR * GAP_S), dtype=np.float32)
    for item in sorted(plan["items"], key=lambda it: it["shard"]):
        path = find(args.artifacts, f"shard-{item['shard']:02d}.wav")
        if not path:
            missing.append(item["shard"])
            continue
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR:
            n = int(round(len(audio) * SR / sr))
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
        pieces.append(audio.astype(np.float32))
        pieces.append(gap)
        durations.append({"shard": item["shard"], "seconds": round(len(audio) / SR, 1),
                          "sentences": item["sentences"]})

    if missing:
        print(f"missing shards: {missing}", file=sys.stderr)
        json.dump({"missing": missing}, open(os.path.join(args.out, "merge.json"), "w"), indent=1)
        return 1

    audio = np.concatenate(pieces)
    wav = os.path.join(args.out, "episode.wav")
    sf.write(wav, audio, SR, subtype="PCM_16")
    mp3 = os.path.join(args.out, "episode.mp3")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-ac", "1", "-ar", "44100",
                    "-c:a", "libmp3lame", "-b:a", "32k", mp3], check=True)

    seconds = len(audio) / SR
    result = {"shards": len(durations), "audio_seconds": round(seconds, 1),
              "audio_minutes": round(seconds / 60, 2),
              "sentences": sum(d["sentences"] for d in durations),
              "per_shard": durations}
    json.dump(result, open(os.path.join(args.out, "merge.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k != "per_shard"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
