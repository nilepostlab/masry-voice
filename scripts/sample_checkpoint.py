#!/usr/bin/env python3
"""Say one line with whatever checkpoint a training run has saved so far.

    python scripts/sample_checkpoint.py --run-dir runs/masry-vits-... --out sample.wav

Used by the notebook every fifteen minutes: a loss curve does not tell you whether the voice is
getting better, and a fifteen-second listen does.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

DEFAULT_TEXT = "الجملة دي مكتوبة عشان نسمع منها أول ما يطلع checkpoint جديد، مش من حلقة."


def newest_checkpoint(run_dir: str) -> str:
    cands = glob.glob(os.path.join(run_dir, "**", "checkpoint_*.pth"), recursive=True)
    cands += glob.glob(os.path.join(run_dir, "**", "best_model*.pth"), recursive=True)
    cands = [c for c in cands if os.path.getsize(c) > 1_000_000]
    if not cands:
        return ""
    return max(cands, key=os.path.getmtime)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default="sample.wav")
    ap.add_argument("--text", default="")
    ap.add_argument("--text-file", default="")
    ap.add_argument("--speaker", default="")
    ap.add_argument("--pick-speaker", default="")
    args = ap.parse_args()

    import soundfile as sf
    from TTS.utils.synthesizer import Synthesizer

    ckpt = newest_checkpoint(args.run_dir)
    if not ckpt:
        print("no checkpoint yet")
        return 0
    cfg = os.path.join(os.path.dirname(ckpt), "config.json")
    text = args.text or (open(args.text_file, encoding="utf-8").read().strip()
                         if args.text_file else DEFAULT_TEXT)
    synth = Synthesizer(tts_checkpoint=ckpt, tts_config_path=cfg, use_cuda=os.environ.get("USE_CUDA", "1") == "1")

    speaker = args.speaker
    if not speaker:
        speakers = getattr(synth, "tts_model", None) and getattr(synth.tts_model, "speaker_manager", None)
        names = list(speakers.speaker_names) if speakers and speakers.speaker_names else []
        if args.pick_speaker and args.pick_speaker in names:
            speaker = args.pick_speaker
        elif names:
            speaker = names[0]

    wav = synth.tts(text=text, speaker_name=speaker or None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, wav, synth.output_sample_rate)
    meta = dict(checkpoint=os.path.basename(ckpt), update=os.path.getmtime(ckpt),
                speaker=speaker, seconds=round(len(wav) / synth.output_sample_rate, 2),
                text=text[:120])
    Path(args.out).with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")
    print("wrote", args.out, meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
