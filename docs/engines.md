# Open engines: what was measured, and what it costs to run

Every number here was measured on this box: **2 CPU cores, 2 GB RAM, no GPU**,
which is half of what a free `ubuntu-latest` GitHub runner gives you (4 cores,
16 GB). Treat the runner numbers as a floor: it should be faster, not slower.

## The short version

| engine | params | licence | commercial | dialect | hardware | measured |
|---|---|---|---|---|---|---|
| **kemetone** | 82 M | Apache-2.0 | yes | Egyptian (Cairene) | CPU only | **0.55x realtime** on 2 cores |
| **chatterbox** (`oddadmix/lahgtna-chatterbox-v1`) | 0.5 B | MIT | yes | Egyptian among Arabic dialects | GPU, or a slow CPU | not yet measured on CPU |
| voicetut (already in the repo) | 612 M | Apache-2.0 | yes | Egyptian, 15 voices | GPU | rejected by the owner on listening, see [voices.md](voices.md) |
| tinyvoca (the repo default) | 5.7 M | Apache-2.0 | yes | Egyptian | CPU | ~38x realtime (repo README) |
| edge (Microsoft ar-EG) | — | service terms, not weights | no | Egyptian (MSA-ish delivery) | network | instant |

Rejected on licence, not on quality:

| model | licence field | why it is out |
|---|---|---|
| `SWivid/Habibi-TTS` (EGY) | `cc-by-nc-sa-4.0` | The card says Apache-2.0 in prose, the weights repo declares NC, and no per-checkpoint licence file exists. Not shippable. |
| `coqui/XTTS-v2`, and everything built on it (`OmarSamir/EGTTS-V0.1`, `KickItLikeShika/NileTTS-XTTS`) | CPML 1.0.0 | Non-commercial, outputs included. |
| `SWivid/F5-TTS` base and most community checkpoints | `cc-by-nc-4.0` | Non-commercial. |
| `ehabnegm/masri-higgs-v3-egyptian-tts` | `other` → `higgs-audio-v3` | Custom terms, not reviewed as commercial. |

Shippable and worth a GPU look, but not run here (they need a GPU with 8-16 GB
and one of them is gated on the Hub):

| model | params | licence | note |
|---|---|---|---|
| `openbmb/VoxCPM2` | 2 B | Apache-2.0 | Arabic among 30 languages, 48 kHz |
| `MLOpsMENA/Masry-Speech` | 2 B + LoRA | Apache-2.0 | Egyptian + code-switching, 48 kHz, gated repo |

## KemeTone: the loader trap

`Rabe3/kemetone` ships weights saved by a torch where `weight_norm` had already
moved to `parametrizations` (`*.parametrizations.weight.original0/1`). The
`kokoro` runtime installed from PyPI still builds the older `*.weight_g/.weight_v`
modules, and its own loader wraps the mismatch in `except: ... strict=False`.
The model then comes up with random weights, and the only symptom is audio that
sounds like noise. `engines_open._kemetone_key` remaps the two key shapes before
loading; with it the same checkpoint speaks properly.

Measured after the fix, sentence by sentence, on 2 cores:

```
sent 0:  7.3 s audio in 4.1 s
sent 1:  7.0 s audio in 3.9 s
sent 2: 10.6 s audio in 5.6 s
sent 3: 14.3 s audio in 7.9 s
sent 4: 13.5 s audio in 7.8 s
sent 5:  7.0 s audio in 3.7 s
```

That is a realtime factor of **0.55**. A 74-minute episode is 4 440 s of audio,
so about **41 minutes of wall clock on 2 cores**, and less on a 4-core runner.
It fits inside one `ubuntu-latest` job with room to spare.

Two things KemeTone does not do:

- **One voice, female.** No cloning, no second speaker, no style prompt.
- **It wants diacritics.** Undiacritized input still synthesizes, but the short
  vowels are guessed the MSA way, which is exactly the accent it exists to avoid.
  A diacritizer step in front of it is the single biggest quality lever, and it
  is not in this patch.

## Chatterbox: why it is here and what to watch

MIT weights, an Egyptian-capable checkpoint with the upstream file layout
(`oddadmix/lahgtna-chatterbox-v1` ships `s3gen.pt`, `ve.pt`,
`grapheme_mtl_merged_expanded_v1.json`, `conds.pt`), and `from_local` accepts it
without any patching. The other Egyptian Chatterbox fine-tunes
(`oddadmix/chatterbox-egyptian-v0`, `NAMAA-Space/NAMAA-Egyptian-TTS`) ship a
different layout (`s3gen.safetensors`, `mtl_tokenizer.json`) and need the
author's own fork to load, so they are not wired in.

`chatterbox-tts` pins `torch==2.6.0`, so it brings its own torch and it is a
large install. On a CPU it works but nobody has measured how slowly yet: the
workflow's `timing.json` is the point of the first run. If the realtime factor
comes out above ~0.8 on the runner, an episode no longer fits in one job and
this engine is a GPU-only option.

## How to measure one on a runner

`.github/workflows/render.yml` is a manual workflow: pick the engine, the script, the voice and a
character limit, and it renders, times itself, and uploads the wav, the mp3 and a `timing.json`.

```bash
gh workflow run render.yml -f engine=kemetone -f script=examples/bench-74min.txt \
   -f voice=kemetone -f max_chars=0
```

`examples/bench-74min.txt` is a timing fixture: the example episode's narration repeated to about
74 minutes of speech, so an episode-sized run can be timed without anyone's real script sitting in
a public repository. Leave `max_chars=0` to render all of it.
