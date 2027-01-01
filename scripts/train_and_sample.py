#!/usr/bin/env python3
"""Train, and every few minutes say a line with the newest checkpoint.

    python scripts/train_and_sample.py --manifest data_legal/manifest.csv \
        --out /content/drive/MyDrive/masry-vits --every-minutes 15

Training runs as a child process so the sampler keeps working while it does. The sampler writes a
wav next to the run in Drive, so a Colab session that dies still leaves a voice you can listen to
and a checkpoint you can resume from.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every-minutes", type=float, default=15.0)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--save-step", type=int, default=500)
    ap.add_argument("--text-file", default=str(HERE.parent / "examples" / "voice-sample.txt"))
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    samples = out / "samples"
    samples.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, str(HERE / "train_vits.py"), "--manifest", args.manifest,
           "--out", args.out, "--epochs", str(args.epochs), "--batch", str(args.batch),
           "--lr", str(args.lr), "--save-step", str(args.save_step)]
    if args.no_resume:
        cmd.append("--no-resume")
    # the sample should be the voice we have most of, not whichever speaker sorts first
    by_hours = {}
    for r in csv.DictReader(open(args.manifest, encoding="utf-8"), delimiter="|"):
        by_hours[r["speaker"]] = by_hours.get(r["speaker"], 0.0) + float(r["seconds"])
    best_speaker = max(by_hours, key=by_hours.get) if by_hours else ""
    print("sampling with speaker", best_speaker, round(by_hours.get(best_speaker, 0) / 3600, 2), "h", flush=True)

    log = open(out / "train.log", "a", buffering=1, encoding="utf-8")
    print("training:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)

    last = ""
    while True:
        time.sleep(args.every_minutes * 60)
        alive = proc.poll() is None
        newest = max((p for p in out.rglob("checkpoint_*.pth")), key=os.path.getmtime, default=None)
        if newest and str(newest) != last:
            last = str(newest)
            stamp = time.strftime("%H%M")
            target = samples / f"sample-{stamp}.wav"
            r = subprocess.run([sys.executable, str(HERE / "sample_checkpoint.py"),
                                "--run-dir", str(newest.parent), "--out", str(target),
                                "--text-file", args.text_file,
                                "--pick-speaker", best_speaker],
                               capture_output=True, text=True)
            print(("[sample] " + (r.stdout or r.stderr).strip()[-300:]), flush=True)
        if not alive:
            break
    print("training finished with", proc.returncode, flush=True)
    return proc.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
