#!/usr/bin/env python3
"""Turn a sample wav into the number we compare models by.

    python scripts/score_sample.py --wav sample.wav --expected examples/voice-sample.txt

A checkpoint by itself says nothing. This transcribes the sample with faster-whisper and diffs it
against the text it was asked to say, using the same normalisation as scripts/compare_transcript.py,
so every sample in a run gets the same measurement and the numbers are comparable across models,
sizes and training budgets.

Appends one JSON line per run to --scores (default: scores.jsonl next to the wav), so a training run
builds its own history without anyone copying numbers by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def transcribe(wav: str, model_size: str, device: str, compute_type: str) -> str:
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(wav, language="ar", beam_size=5, vad_filter=False)
    return " ".join(s.text.strip() for s in segments).strip()


def score(expected_path: str, heard_text: str) -> dict:
    """Same comparison compare_transcript.py prints, so the numbers line up with earlier runs."""
    import subprocess
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
        fh.write(heard_text + "\n")
        heard_path = fh.name
    out = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "compare_transcript.py"),
                          "--expected", expected_path, "--heard", heard_path, "--json"],
                         capture_output=True, text=True)
    Path(heard_path).unlink(missing_ok=True)
    if out.returncode != 0:
        raise SystemExit(f"compare_transcript failed: {out.stderr[-400:]}")
    return json.loads(out.stdout)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--expected", required=True)
    ap.add_argument("--whisper", default="medium",
                    help="medium measured 16.1%% WER against human transcripts on 1 h of FLEURS ar_eg; "
                         "small measured 27.3%% on the same hour, so small is not good enough to judge a model")
    ap.add_argument("--device", default="auto", help="auto picks cuda when torch sees one")
    ap.add_argument("--compute-type", default="")
    ap.add_argument("--scores", default="")
    ap.add_argument("--label", default="", help="which model/step this sample is from")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    compute = args.compute_type or ("float16" if device == "cuda" else "int8")

    t0 = time.time()
    heard = transcribe(args.wav, args.whisper, device, compute)
    report = score(args.expected, heard)
    line = dict(label=args.label or Path(args.wav).stem, wav=str(args.wav),
                whisper=args.whisper, device=device, seconds=round(time.time() - t0, 1),
                heard=heard, **{k: report[k] for k in ("expected_words", "heard_words", "matched_words",
                                                      "errors") if k in report})
    print(json.dumps(line, ensure_ascii=False))

    scores = Path(args.scores) if args.scores else Path(args.wav).parent / "scores.jsonl"
    scores.parent.mkdir(parents=True, exist_ok=True)
    with open(scores, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
