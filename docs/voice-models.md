# Which open model can carry one Egyptian voice

Surveyed 2 Jan 2027. Two filters decide everything, and they are not negotiable: the licence has to
allow commercial use of the fine-tune, and the model has to speak Arabic at all. A model that fails
either one is not a candidate, however good it sounds.

## The three candidates

| model | licence | params | Arabic | fine-tune path | T4 16 GB | note |
|---|---|---|---|---|---|---|
| **VoxCPM2** (`openbmb/VoxCPM2`) | Apache-2.0 | 2 B | yes, 30 languages | official LoRA and full SFT scripts, guide says as little as 5-10 min of audio | LoRA is ~20 GB at batch 16 in their table, so batch 1-4 plus accumulation; needs a real run to confirm | 48 kHz output, 2M+ h training data. The strongest documented path |
| **Chatterbox** (`ResembleAI/chatterbox`) | MIT | 0.5 B | yes, multilingual incl. Arabic | community fine-tune scripts; the base is MIT so both the adapter and the result can be published | fits comfortably | We already heard an Egyptian Chatterbox clone and the show's owner rejected it on listening. A fine-tune may fix that, but the evidence so far is against it |
| **Masry-Speech** (`MLOpsMENA/Masry-Speech`) | Apache-2.0 | 2 B + LoRA | Egyptian, with code-switching | gated repo: the card is not readable until the terms are accepted, so the recipe is unknown | a 2 B LoRA should fit; unverified | The only candidate that is Egyptian before we touch it |

## The reference, not a candidate

**Higgs TTS 3 / Masri-Higgs v3** (4.043 B) is the best Egyptian model we have numbers for: its card
reports WER 0.1012 and CER 0.0145 on 40 held-out clips, with a full public recipe (LoRA r=64, 1,134
steps, 1,134 steps on 1x A100 80 GB in about 4 h). It is also under the Boson research and
non-commercial licence, which needs a written commercial licence for a fine-tune that is distributed
and leaves internal-only use grey. See [licensing.md](licensing.md). Until Boson answers, it is a
quality reference, not a training target.

## Ruled out

| model | why |
|---|---|
| F5-TTS | weights CC-BY-NC-4.0 |
| XTTS-v2 (Coqui) | CPML 1.0.0, non-commercial, outputs included |
| Fish Speech / OpenAudio S1 | CC-BY-NC-SA-4.0 |
| MaskGCT | CC-BY-NC-4.0 |
| Spark-TTS | CC-BY-NC-SA-4.0 |
| OuteTTS | CC-BY-NC-SA-4.0 |
| IndexTTS-2 | no licence field on the card |
| CosyVoice2, MegaTTS3, Kokoro, Zonos, Dia, CSM-1B, OpenVoiceV2, Orpheus | Apache-2.0 or MIT, but Arabic is not in their language lists |

## What "winning" means, in numbers

Not "more human than Gemini". The measurable axes where a fine-tuned open model can beat Sadaltager
are the ones already written into `scripts/scorecard-bar.json`:

- **Egyptian lexicon accuracy** at or above 90%, with Cairene qaf in at least 80% of the qaf words
  in the evaluation set (`scripts/dialect_eval.py` counts them on every run). Gemini reads the text it is given; we control the phonemes.
- **Intelligibility** within the 16.1% whisper-medium floor of the reference.
- **Zero quota**, and weights we own.

The first is the one that decides it. If the model pronounces Egyptian better than the reference on
the same 20 sentences, the argument is over whatever the timbre sounds like.
