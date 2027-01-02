# Licences: what we may train on, and what we must say out loud

Read this before adding a dataset, a checkpoint, or a model to a workflow. Every line here comes
from the licence text or the dataset card, checked on the date beside it.

## The engine we ship: Higgs TTS 3 is not open source

`bosonai/higgs-tts-3-4b` and everything built on it (including
`ehabnegm/masri-higgs-v3-egyptian-tts`, the 4 B checkpoint the show uses) is under the **Boson
Higgs TTS 3 Research and Non-Commercial License**, last updated 8 July 2026. Checked 2 Jan 2027.

| what we want to do | allowed? | the clause |
|---|---|---|
| make episodes with it and publish them, including monetized ones | **yes**, free | II-A Creator Use Grant |
| put that audio in an episode, ad-supported or subscription | **yes**, free | II-A(a) |
| fine-tune it, and publish or distribute the fine-tuned weights | **no** | II-A(c)(ii): fine-tuning or creating a Derivative Work *for resale or distribution* needs a separate written licence |
| host it behind an API, or embed it in a product for other people | **no** | II-A(c)(i) and (iii) |
| fine-tune it and use the result only to make our own episodes | **grey** | the licence forbids fine-tuning *for resale or distribution* and says nothing about internal-only use. Ask Boson in writing before betting a GPU session on it |

### The one requirement we owe

Every published episode made with Higgs needs a visible acknowledgment. Suggested string, from the
licence:

> This audio was created with Boson AI's Higgs Audio — https://www.boson.ai/higgs-audio

It belongs in the episode description or show notes, not buried at the bottom of credits.

**No published episode uses Higgs.** Checked 2 Jan 2027 against the show's own RSS
(`anchor.fm/s/11c0f8b20`): seven items are live (six on 29 Dec 2026, «الرصد» on 1 Jan 2027) and the
rest are uploaded but scheduled for later dates. Every one of them was narrated by the built-in
Gemini voice: episode audio reaches the producers from the main agent under a **30-minute daily
generation cap**, and that cap belongs to the Gemini voice, not to Higgs. The Higgs renders in this
repository are runner tests (a 2:39 and a 2:30 take of «الطاعون», the matrix runs) that were never
uploaded.

So the acknowledgment is owed the first time a Higgs render is published, not before. It goes in
the publishing template that day, and this paragraph is the thing to update when it happens.

### Rules this puts on the repo

- Never commit Higgs-derived weights, adapters or merged checkpoints. The licence forbids
  distributing a Derivative Work, and a public repo is distribution.
- A Higgs fine-tune stays private until Boson answers.
- Boson's contact for a commercial licence: contact@boson.ai.

### What was removed on 2 Jan 2027, and why

This file listed two things as out while the repository still ran them. Both are gone:

- `scripts/finetune_prep.py` and `scripts/finetune_prep2.py` built a training set from the show's
  own published episodes, and `finetune.yml`, `finetune2.yml` and `finetune2-sample.yml` were the
  arms that used it. Those episodes are Gemini TTS output: Google's terms do not allow training on
  it, and the audio carries SynthID. The table above calls this out; the code was still doing it.
- The `habibi` arm of `clone-strong.yml` and `scripts/clone_strong.py` rendered with
  `SWivid/Habibi-TTS`, whose weights declare CC-BY-NC-SA-4.0. The workflow called it Apache-2.0,
  which is the card's prose, not its weights. The other arms in that suite stay: they are
  evaluation renders, not training, and each carries its own line above.

## What we may train on

| source | licence | verdict |
|---|---|---|
| `facebook/omnilingual-asr-corpus` | CC-BY-4.0 | train, attribute |
| `google/fleurs` (ar_eg) | CC-BY-4.0 | train, attribute |
| `Dr-AliGomaa/ar-eg-dataset` | apache-2.0, card states the speaker's express permission | train. 50 h, one speaker, lecture register |
| `MBZUAI/ArVoice` parts 3 and 4 | CC-BY-4.0 | train |
| `MBZUAI/ArVoice` parts 1 and 2 | CC-BY-4.0 repo, signed data-use agreement for the main subset | request the agreement first |

## What is out, and why

| source | why |
|---|---|
| our own published episodes | they are Gemini TTS output. Google's terms do not allow training on it, and the audio carries SynthID. It is also the dataset the show's owner stopped on 1 Jan 2027 |
| `MohamedGomaa30/EGYSpeak` (claims CC-BY-4.0, 147,979 single-speaker clips) | the upstream Kaggle dataset `fadisarwat/egyptian-arabic-lines` is **GPL 3** (Kaggle API, 2 Jan 2027). The CC-BY is a third-party re-label |
| `UBC-NLP/Casablanca` (Egypt) | CC-BY-NC-ND 4.0 |
| `ehabnegm/masri-podcast-300h-egyptian-tts`, `masri-100h-*` | CC-BY-NC-4.0 |
| `SWivid/Habibi-TTS` (EGY) | weights declare CC-BY-NC-SA-4.0 while the card says Apache-2.0 in prose |
| `coqui/XTTS-v2` and everything on it | CPML 1.0.0, non-commercial, outputs included |
| `SWivid/F5-TTS` base | CC-BY-NC-4.0 |
| `oddadmix/dialectal-arabic-lahgtna-v2` | no licence field at all. Discussion open on the Hub since 1 Jan 2027 |
| NileTTS, `echidna-egyptian-tts`, `masterofaudio2077/*` | synthetic speech, and the source voice is not identified |
| `fabhaus/masri_audio_transcription` | MIT on the card, no provenance, no speaker labels: a declared licence on an unexplained corpus is not a licence we can rely on |

## The open question that decides the next GPU session

Fine-tuning Higgs for our own episodes only. Either Boson says yes in writing, or we move to a base
whose weights are open, or we record our own speaker and train on that. Nothing else changes: the
data side is already licensed, and 50 hours of one consented Egyptian speaker are sitting in the
notebook.
