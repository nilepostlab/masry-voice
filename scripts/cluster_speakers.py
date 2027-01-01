#!/usr/bin/env python3
"""Give FLEURS real speakers.

    python scripts/cluster_speakers.py --manifest data_legal/manifest.csv --out data_legal

FLEURS ships without speaker ids, so its 7.9 hours sit under one label and a multi-speaker model
would learn a blur instead of voices. This computes an ECAPA speaker embedding for every clip of
that source and clusters them, then rewrites the manifest with the clusters as speakers and
reports how many hours each cluster holds.

Clips whose cluster is a singleton are dropped: one clip is not a voice.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data_legal/manifest.csv")
    ap.add_argument("--out", default="data_legal")
    ap.add_argument("--source", default="fleurs")
    ap.add_argument("--distance", type=float, default=0.30)
    ap.add_argument("--min-cluster-minutes", type=float, default=3.0)
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from sklearn.cluster import AgglomerativeClustering
    from speechbrain.inference.speaker import EncoderClassifier

    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))
    enc = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/ecapa",
        run_opts={"device": "cpu"},
    )

    path = Path(args.manifest)
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter="|"))
    target = [r for r in rows if r["source"] == args.source]
    print(f"{len(target)} clips from {args.source}", flush=True)

    emb, keep = [], []
    for i, r in enumerate(target):
        audio, sr = sf.read(r["file"], dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:                                  # ECAPA was trained at 16 kHz
            n = int(round(len(audio) * 16000 / sr))
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype("float32")
        wav = torch.from_numpy(audio).unsqueeze(0)
        with torch.no_grad():
            e = enc.encode_batch(wav).squeeze().cpu().numpy()
        emb.append(e / (np.linalg.norm(e) + 1e-9))
        keep.append(r)
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(target)} embedded", flush=True)

    X = np.vstack(emb)
    labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=args.distance).fit_predict(X)
    print("clusters:", len(set(labels)), flush=True)

    hours, counts = defaultdict(float), defaultdict(int)
    for r, lab in zip(keep, labels):
        hours[int(lab)] += float(r["seconds"])
        counts[int(lab)] += 1

    good = {c for c in hours if hours[c] >= args.min_cluster_minutes * 60 and counts[c] >= 5}
    print("clusters kept:", len(good), flush=True)

    rewritten, dropped = [], 0
    for r in rows:
        if r["source"] != args.source:
            rewritten.append(r)
            continue
        lab = int(labels[keep.index(r)]) if r in keep else -1
        if lab not in good:
            dropped += 1
            continue
        r = dict(r, speaker=f"{args.source}-c{lab:02d}")
        rewritten.append(r)

    out = Path(args.out)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "text", "speaker", "seconds", "source", "licence", "split"],
                           delimiter="|")
        w.writeheader()
        w.writerows(rewritten)

    per_speaker = defaultdict(float)
    for r in rewritten:
        per_speaker[r["speaker"]] += float(r["seconds"])
    top = sorted(per_speaker.items(), key=lambda kv: -kv[1])
    report = dict(
        clips_kept=len(rewritten), clips_dropped=dropped,
        hours_total=round(sum(per_speaker.values()) / 3600, 2),
        speakers=len(per_speaker),
        top_speakers=[dict(speaker=k, hours=round(v / 3600, 2)) for k, v in top[:20]],
        clusters_before_filter=len(hours),
    )
    (out / "speakers.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
