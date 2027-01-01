#!/usr/bin/env python3
"""Train one multi-speaker Egyptian VITS on open-licence speech.

    python scripts/train_vits.py --manifest data_legal/manifest.csv --out runs/masry-vits

The dataset is a manifest (file|text|speaker|seconds|source|licence|split), which is what
scripts/legal_data.py writes. Character input, no phonemiser, 24 kHz: the model learns the
pronunciation of the language from the audio instead of from an English-centric G2P.

It resumes: point --out at a folder that already holds a run and the trainer continues from the
newest checkpoint there. That is what makes a 12-hour Colab session enough for a multi-day job.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import random
import sys
from pathlib import Path

ARABIC_CHARS = "ابتثجحخدذرزسشصضطظعغفقكلمنهويىءآأإؤئةًٌٍَُِّْـ "
PUNCT = "،.!؟ "


def read_manifest(path: str, eval_share: float, seed: int = 13):
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter="|"))
    rows = [r for r in rows if r.get("file") and r.get("text") and r.get("speaker")]
    speakers = sorted({r["speaker"] for r in rows})
    random.Random(seed).shuffle(rows)
    cut = max(1, int(len(rows) * eval_share))
    eval_rows, train_rows = rows[:cut], rows[cut:]
    return train_rows, eval_rows, speakers


def formatter(root_path, meta_file, ignored_speakers=None, **kwargs):
    """coqui 0.28 wants one list here; it makes its own eval split from it."""
    path = meta_file if os.path.isabs(meta_file) else os.path.join(root_path, meta_file)
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter="|"))
    return [dict(text=r["text"], audio_file=r["file"], wav_file=r["file"],
                 speaker_name=str(r["speaker"]), root_path=root_path) for r in rows
            if r.get("file") and r.get("text") and r.get("speaker")]


def newest_run(out: Path) -> str:
    cands = sorted(glob.glob(str(out / "**" / "config.json"), recursive=True),
                   key=lambda p: os.path.getmtime(p))
    return str(Path(cands[-1]).parent) if cands else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="runs/masry-vits")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-share", type=float, default=0.02)
    ap.add_argument("--save-step", type=int, default=1000)
    ap.add_argument("--continue-path", default="")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after this many steps (0 = run the epochs out). A baseline that gets "
                         "a fixed compute budget is comparable; one that gets 400 epochs on a T4 is not")
    args = ap.parse_args()

    from trainer import Trainer, TrainerArgs
    from TTS.config.shared_configs import BaseAudioConfig, BaseDatasetConfig
    from TTS.tts.configs.shared_configs import CharactersConfig
    from TTS.tts.configs.vits_config import VitsConfig
    from TTS.tts.datasets import load_tts_samples
    from TTS.tts.models.vits import Vits, VitsArgs

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = str(Path(args.manifest).resolve())

    dataset_config = BaseDatasetConfig(formatter="", path=str(Path(manifest).parent),
                                       meta_file_train=Path(manifest).name, language="ar")

    audio_config = BaseAudioConfig(sample_rate=24000, win_length=1024, hop_length=256,
                                   num_mels=80, mel_fmin=0, mel_fmax=None, fft_size=1024,
                                   preemphasis=0.0, signal_norm=False, symmetric_norm=True,
                                   max_norm=1.0, clip_norm=False, do_trim_silence=True)
    chars = CharactersConfig(characters=ARABIC_CHARS, punctuations=PUNCT,
                             pad="<PAD>", eos="<EOS>", bos="<BOS>", blank="<BLNK>")

    config = VitsConfig(
        audio=audio_config,
        characters=chars,
        use_phonemes=False,
        model_args=VitsArgs(use_sdp=True),
        datasets=[dataset_config],
        batch_size=args.batch,
        eval_batch_size=args.batch,
        num_loader_workers=2,
        num_eval_loader_workers=1,
        epochs=args.epochs,
        lr=args.lr,
        lr_gen=args.lr,
        lr_disc=args.lr,
        save_step=args.save_step,
        save_n_checkpoints=2,
        save_checkpoints=True,
        save_best_after=args.save_step * 2,
        print_step=25,
        plot_step=200,
        run_eval=True,
        test_delay_epochs=1,
        output_path=str(out),
        run_name="masry-vits",
    )
    if args.max_steps:
        # set after construction: an unknown key cannot break the config constructor, and the
        # trainer reads it back if this coqui version supports it
        config.max_steps = args.max_steps
        print("max_steps:", args.max_steps, flush=True)

    # coqpit can drop values given as objects, so write them where the tokenizer reads them
    ch = config.characters
    for k, v in dict(characters=ARABIC_CHARS, punctuations=PUNCT, pad="<PAD>", eos="<EOS>",
                     bos="<BOS>", blank="<BLNK>", is_unique=False, is_sorted=True).items():
        try:
            ch[k] = v
        except TypeError:
            setattr(ch, k, v)

    train_samples, eval_samples = load_tts_samples(
        config, eval_split=True, eval_split_size=args.eval_share,
        formatter=formatter)

    speakers = sorted({s["speaker_name"] for s in train_samples})
    print(f"train clips {len(train_samples)}, eval clips {len(eval_samples)}, speakers {len(speakers)}",
          flush=True)
    print("speakers:", speakers[:20], flush=True)

    model = Vits(config)

    continue_path = args.continue_path or ("" if args.no_resume else newest_run(out))
    trainer_args = TrainerArgs(continue_path=continue_path) if continue_path else TrainerArgs()
    if continue_path:
        print("resuming from", continue_path, flush=True)

    trainer = Trainer(trainer_args, config, output_path=str(out), model=model,
                      train_samples=train_samples, eval_samples=eval_samples)
    trainer.fit()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
