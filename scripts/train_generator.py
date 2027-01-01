#!/usr/bin/env python3
"""Train the neural waveform head that tiny-voca-neural uses.

    python scripts/train_generator.py --features features --out runs/generator

tiny-voca's own training code stops at the source-filter head: the 1.2M neural generator that
makes the Egyptian model sound the way it does is shipped as inference code only. This trains that
generator on the mel frames the acoustic model produces, which is how a neural vocoder is trained
normally (ground-truth mel in, waveform out), and then saves a checkpoint in the same format the
released model uses, so `tiny_voca_neural.load` reads it.

The generator architecture and its class come from the released Apache-2.0 code, not from a
reimplementation: the same dim/layers/mult/n_fft/hop as their checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def stft_loss(wave, target, ffts=(512, 1024, 2048), hops=(128, 256, 512)):
    """Multi-resolution STFT: spectral convergence plus log-magnitude L1, the usual pair."""
    total = 0.0
    for n_fft, hop in zip(ffts, hops):
        win = torch.hann_window(n_fft, device=wave.device)
        a = torch.stft(wave, n_fft, hop, window=win, center=True, return_complex=True).abs()
        b = torch.stft(target, n_fft, hop, window=win, center=True, return_complex=True).abs()
        total = total + torch.norm(a - b) / (torch.norm(b) + 1e-7)
        total = total + F.l1_loss(torch.log(a + 1e-7), torch.log(b + 1e-7))
    return total / len(ffts)


def mel_of(wave, n_fft, hop, n_mels, sr, device):
    import torchaudio
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_fft=n_fft, hop_length=hop,
                                               n_mels=n_mels, power=2.0).to(device)
    return torch.log(torch.clamp(mel(wave), min=1e-5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="the prepare output directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seconds", type=float, default=30000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--code", default="", help="directory holding tiny_voca_neural.py")
    args = ap.parse_args()

    import sys
    if args.code:
        sys.path.insert(0, args.code)
    from tiny_voca_neural import Generator
    from tiny_voca.config import Config

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = Config()
    gen_cfg = dict(n_mels=config.n_mels, dim=192, layers=4, mult=3, n_fft=config.n_fft, hop=config.hop)
    generator = Generator(**gen_cfg).to(device)
    opt = torch.optim.AdamW(generator.parameters(), lr=args.lr, betas=(0.8, 0.99))

    rows = [json.loads(l) for l in open(Path(args.features) / "train.jsonl", encoding="utf-8") if l.strip()]
    items = []
    for r in rows:
        p = Path(args.features) / r["path"]
        if p.is_file():
            items.append(torch.load(p, map_location="cpu", weights_only=True))
    print(f"{len(items)} feature files, generator {sum(p.numel() for p in generator.parameters())/1e6:.2f}M params", flush=True)
    if not items:
        raise SystemExit("no feature files")

    resume = out / "generator_last.pt"
    step = 0
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        generator.load_state_dict(state["generator"])
        opt.load_state_dict(state["optimizer"])
        step = int(state["step"])
        print("resuming from step", step, flush=True)

    started = time.time()
    generator.train()
    order = torch.randperm(len(items))
    cursor = 0
    while step < args.steps:
        if time.time() - started > args.max_seconds:
            print("time budget reached at step", step, flush=True)
            break
        batch = []
        for _ in range(args.batch):
            if cursor >= len(order):
                order = torch.randperm(len(items)); cursor = 0
            batch.append(items[order[cursor]]); cursor += 1
        waves = torch.nn.utils.rnn.pad_sequence([b["wave"] for b in batch], batch_first=True).to(device)
        mels = torch.nn.utils.rnn.pad_sequence([b["mel"] for b in batch], batch_first=True).to(device)
        n = min(waves.shape[-1], mels.shape[1] * config.hop)
        waves, mels = waves[..., :n], mels[:, : n // config.hop]
        pred = generator(mels)[..., :n]
        pred_mel = mel_of(pred, config.n_fft, config.hop, config.n_mels, config.sample_rate,
                          device).transpose(1, 2)          # [B, frames, n_mels]
        frames = min(pred_mel.shape[1], mels.shape[1])
        l_mel = F.l1_loss(pred_mel[:, :frames], mels[:, :frames])
        l_stft = stft_loss(pred, waves)
        loss = l_mel + l_stft
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 25 == 0:
            print(f"step {step} mel {l_mel.item():.4f} stft {l_stft.item():.4f}", flush=True)
        if step % args.save_every == 0:
            torch.save(dict(generator=generator.state_dict(), optimizer=opt.state_dict(), step=step,
                            generator_config=gen_cfg, config=config.to_dict()), out / "generator_last.pt")
    torch.save(dict(generator=generator.state_dict(), optimizer=opt.state_dict(), step=step,
                    generator_config=gen_cfg, config=config.to_dict()), out / "generator_last.pt")
    print(json.dumps(dict(step=step, params=sum(p.numel() for p in generator.parameters()))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
