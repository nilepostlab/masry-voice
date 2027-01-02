# Voice data: what was trained on, and under what terms

`scripts/legal_data.py` assembles open-licence Egyptian Arabic speech into one manifest, and this
file is the record it points at. Two rules decide what may be in it: the licence has to allow
commercial use, and the audio has to be speech rather than something a commercial TTS produced.

## Sources wired into `legal_data.py`

| source | dataset | subset | licence | what it gives |
| --- | --- | --- | --- | --- |
| `omnilingual` | `facebook/omnilingual-asr-corpus` | `arz_Arab` | CC BY 4.0 | spontaneous answers, speaker ids |
| `fleurs` | `google/fleurs` | `ar_eg` | CC BY 4.0 | read sentences, no speaker ids |

Both are redistributable with attribution, and neither is stored in this repository: the script
downloads them, converts every clip to 24 kHz mono, and writes a manifest. What stays here is the
manifest and the trained weights, not the audio.

## What is not in it

- **No commercial TTS output.** Nothing rendered by ElevenLabs, Gemini TTS, Microsoft Edge or any
  other hosted voice is used as training audio. Those engines are used to *render*, and their
  terms are in `NOTICE`.
- **No platform scrapes.** No audio pulled from YouTube, TikTok, Facebook or a podcast host.
- **No broadcast material**, with one recorded exception, below.

## The exception: `MrEzzat/saidi-dialect-speech`

This dataset has no licence. Its own `ATTRIBUTION.md` leaves the copyright holder, the year and the
permission grant blank, and the audio is lifted from broadcast television series. The repository
owner accepted it under a scope narrower than any licence would have given: **training only**.
Nothing derived from it — clip, transcript, waveform or sample — is committed, released or
published. `NOTICE` states the same, `docs/dialect-sources.md` records the reasoning and the
measurement (25 files, 15.14 hours), and `tests/test_no_saidi_weights.py` fails if that promise is
broken.

## The show's own audio

The published episodes are the owner's, are not covered by the repository's licence, and are not
stored here. `docs/audio/sample-episode.mp3` is a 25-second sample the owner publishes under the
repository's own licence; section 0 of `LICENSE` says so.
