# Masri-Higgs: the recipe that works

Everything here was measured on a free `ubuntu-latest` runner (4 cores, 16 GB, no GPU) on
1 January 2027. The numbers are the ones the runs actually printed.

## Why this shape

The Egyptian 4 B checkpoint (`ehabnegm/masri-higgs-v3-egyptian-tts`, plus its
`bosonai/higgs-audio-v2-tokenizer` codec) sits at **15.2–15.3 GB of the runner's 16 GB**. Two
things push it over and kill the runner (`exit 137`, or "runner has received a shutdown signal"):

- generating more frames than it can hold (a long text, or a runaway sentence);
- loading anything else beside it in the same process (whisper large-v3 is 1.5 GB and was enough
  to kill three jobs on its own).

So the recipe has three rules:

1. **Cap the frames.** `HIGGS_MAX_FRAMES=320` (12.8 s of audio per call). `serve_openai.gen_raw`
   defaults to 900; the scripts here wrap it. A sentence longer than the cap gets cut, so the
   text should be split at about 23 words.
2. **One chunk per process, one process per runner.** Memory grows with the frames a session
   generates, so a fresh process per chunk is what makes long text survive. Model load is
   227–275 s, which is the price of that isolation.
3. **Transcribe in a separate process.** `scripts/higgs_long.py asr` and
   `scripts/letters_compare.py asr` exist for exactly this: the ASR must never share memory with
   the model.

## The pronunciation fix

Higgs turns ض into د and ظ into ز in undiacritised Egyptian text. **Hand diacritics on the hard
words fix it** — the same sentence came back as «ضرب الظابط ضربة قاضية» only when written
«ضَرَبَ الظَّابِط ضَرْبَةً قَاضِيَة».

Do not run automatic diacritics (Mishkal) over the whole sentence: it puts classical vowels on
dialect (`الْقَاهِرَةِ`) and the pronunciation gets worse. Use `lexicon/tashkeel-eg.tsv` and
`scripts/apply_lexicon.py`: whole words only, the hard ones only.

## Measured, 1 January 2027

| | |
|---|---|
| realtime factor, per chunk | 9.6 – 47.2 (the runner is the variable, not the text) |
| mean over six chunks | **24.65** |
| model load per runner | 227–275 s |
| peak RSS | 15 190 – 15 260 MB |
| chunks killed and retried | 1 of 6 |
| 74-minute episode on 20 runners | ≈ 91 min of rendering + 4 min load, ≈ 110 min with retries |

## Workflows

- `higgs-chunks.yml` — the production shape: the text is cut into chunks, every chunk gets its
  own runner, a merge job joins them. Text comes from the `TAOON_TEXT` secret; the repo is public
  and the episode is not.
- `higgs-long.yml` — one text file, one process, chunked inside. Use it to measure, not to ship.
- `higgs-matrix.yml` — speed, diacritics, hard letters, neutral speech, three machines.
- `letters-compare.yml` — one sentence four ways, judged by whisper large-v3.
- `clone-strong.yml` — the five cloning models compared on the same 60 s reference.
