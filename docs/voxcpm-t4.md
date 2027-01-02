# VoxCPM2 on one T4

The candidate with a documented LoRA path, an Apache-2.0 licence, and Arabic in its language list.
Everything below comes from the repository at `OpenBMB/VoxCPM` (Apache-2.0, checked 2 Jan 2027) and
the fine-tuning guide.

## What the repository already ships

```
conf/voxcpm_v2/voxcpm_finetune_lora.yaml   the LoRA recipe
scripts/train_voxcpm_finetune.py           the trainer
examples/train_data_example.jsonl          the row format
src/voxcpm/training/                       accelerator, packers, state
```

The shipped LoRA config:

| knob | default | on a T4 |
|---|---|---|
| `batch_size` | 2 | 2 |
| `grad_accum_steps` | 8 (effective 16) | 8, or 16 with `batch_size: 1` |
| `max_batch_tokens` | 8192 | 8192 first; drop to 4096 if it does not fit |
| `num_iters` / `max_steps` | 1000 | 1000 |
| `learning_rate` | 1e-4, warmup 100 | unchanged |
| LoRA | r=32, alpha=32, on the LM and the DiT | unchanged |
| `sample_rate` | 16000 in, 48000 out | our wavs are already 16 kHz |

The guide's ~20 GB figure is for a physical batch of 16 with 8192 tokens. The shipped config is a
physical batch of 2 with accumulation, which is a different memory shape, so the T4 number has to be
measured rather than argued. Expect 1000 steps to take tens of minutes, not hours, at batch 2.

## Data

`scripts/to_voxcpm.py` writes the manifest the trainer reads:

```bash
python scripts/to_voxcpm.py --manifest data_legal/manifest_used.csv \
    --out out/voxcpm --speaker spk05 --hours 3
```

It emits `train.jsonl` / `val.jsonl` with `audio`, `text` and `duration` per row, which is exactly
`examples/train_data_example.jsonl`. Audio has to be 16 kHz mono; ours is.

## The run

```bash
python scripts/train_voxcpm_finetune.py --config_path conf/voxcpm_v2/voxcpm_finetune_lora.yaml
```

with `pretrained_path` pointed at the downloaded `openbmb/VoxCPM2`, and `train_manifest` at the
file above. Checkpoints land in `save_path` every 500 steps, so a disconnected session keeps its
progress.

## What to measure

Same harness as everything else: `scripts/scorecard.py` on `examples/scorecard-sentences.tsv`,
against the reference folder, with `scripts/scorecard-bar.json`. The number that decides it is
Egyptian lexicon accuracy, not timbre.
