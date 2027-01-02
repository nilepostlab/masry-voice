# How we judge the voice: five numbers, written down before the run

The bar lives in `scripts/scorecard-bar.json` and is passed to the harness as `--bar`. Changing it
after a result is how a benchmark stops meaning anything, so it is a file in the repo, not a
sentence in a chat.

## The numbers

| # | number | how | who should win |
|---|---|---|---|
| 1 | intelligibility | errors / expected words, whisper-medium on both sides | parity |
| 2 | Egyptian pronunciation | share of lexicon words heard back correctly, plus the qaf test in `dialect_eval.py` | us |
| 3 | speaker fidelity | ECAPA cosine between a generated clip and real clips of the trained speaker | us |
| 4 | prosody | words per minute, F0 interquartile range in semitones, pause ratio | parity |
| 5 | listening | blind A/B on ten sentences, plus «would you put this in an episode» | the owner |

Number 1 has a floor: whisper-medium itself is 16.1% wrong on an hour of FLEURS against human
transcripts. A difference smaller than that is the scorer, not the voice.

## Running it

```bash
# both sides: one folder each, same ids, same text
python scripts/scorecard.py --manifest out/sentences.tsv \
    --ours out/ours-spk05 --reference out/gemini-sadaltager \
    --label-ours "موديلنا spk05" --label-reference "Gemini Sadaltager" \
    --speaker-ref data_legal/wavs-spk05 --bar scripts/scorecard-bar.json \
    --out out/scorecard.json

# lexicon words: one file per word, <word>.wav
python scripts/scorecard.py --manifest out/sentences.tsv --ours out/ours-spk05 \
    --words-dir out/words-spk05 --word-list data_lexicon_words.txt --asr medium
```

It writes `scorecard.json` and `listening-sheet.txt` next to each other, so the ear and the numbers
sit in the same folder.

**The reference folder never enters a training manifest.** Gemini's own audio is for comparison
only; the notebook's manifest guard already rejects any source that is not in the licensed list.
