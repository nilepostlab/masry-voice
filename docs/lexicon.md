# The pronunciation lexicon

Egyptian Arabic is written without its vowels, and a text-to-speech model handed a bare word
guesses which vowels belong to it: «ميت» comes out "meet", «قبر» comes out with the wrong emphasis.
The front end already writes numbers out as words for the same reason. The lexicon does it for
words: one line per word, the spelling the engine should actually say.

## The layers, and why there is more than one

| file | what it is | how it was checked |
| --- | --- | --- |
| `lexicon/eg.tsv` | words the phonemiser was measured on, one line each with its reading in the comments | run through `arz_frontend` (tiny-voca) and written down |
| `lexicon/tashkeel-eg.tsv` | the hand diacritics that fixed Higgs on the show's own text | rendered, then diffed against the transcript |
| `lexicon/eg-pron.tsv` | the Egyptian dictionary: the words the episodes use, vocalised | every line passes `tests/test_lexicon_layers.py`; `scripts/build_eg_lexicon.py` prints the entry count |
| `lexicon/eg-pron.plain.tsv` | words the dictionary knows but leaves to the engine, with no marks at all | a reference covers them, but its reading cannot be written without a mark we know is wrong |
| `lexicon/en-pron.tsv` | English words the narrator may say inside a sentence, spelled the way an Arabic front end reads them | ARPAbet from CMUdict, mapped to Arabic letters by rule, not by ear |

`masry_voice.lexicon.load()` merges them in that order, first wins. A measured entry is never
overruled by a broad list. `load(path)` reads one file and replaces the stack, which is what
`--lexicon` does in the render and audit workflows.

## What a line means

    written<TAB>spoken<TAB>alternative

`spoken` is the same word, not a translation. Strip its marks and the vowel carriers (ا و ي) and you
get `written` back, up to what Egyptian writing already does: ة/ه, ى/ي, أ/إ/آ/ا, and a letter the
dialect does not say (ذ → د, the ل in «علشان» → «عشان»). No Egyptian word is spelled as its Fusha
equivalent or the reverse; a test enforces this on every line.

`alternative` is a second accepted reading, when the word genuinely has one (بقى: بَقَى / بِقَى).

### The article, «ال»

The article is written the way the engine reads it, and the two cases differ:

- A word that starts with a consonant: `ال` carries no vowel at all (البِيت → ʔalbiːt). A vowel on
  the lam makes the engine insert a whole extra syllable (الِبَطَاطِس → alˌibat̪aːtis, not ʔalbat̪aːtis).
- A word that starts with a وصل alef: the vowel belongs on the word's own alef, not on the lam
  (الاِبتِكَار → alʔˈibtikˌaːr). Put it on the lam and the engine reads a long vowel
  (الِاسْتِقْرَار → aliˈaːstiqraːr); leave the alef bare and it reads the wrong vowel
  (الارْتِفَاع → alˈartifˌaːʕ instead of alʔˈirtifˌaːʕ).

Both rules were checked against a local build of espeak-ng (`-v ar -q --ipa`), not by eye.

## How much it covers

Measured on the script text of four written episodes (42,106 words, 5,122 different words —
the scripts as written, not anyone's messages), with `scripts/build_eg_lexicon.py`:

| | before | after |
| --- | --- | --- |
| entries | 67 | 1,746 |
| words of the episode text the dictionary reaches | 4.2% | 83.5% |
| different words covered | 63 | 1,536 |

That table is the 1,746-entry run of 2 Jan 2027, and it is the last time the coverage was
measured: the dictionary has grown a lot since. `scripts/build_eg_lexicon.py` prints its entry count
and the coverage for whatever text you give it, so re-running it is the way to replace this number.

A word the dictionary does not have is left exactly as it was: no marks, the model's own reading.
That is why the coverage number is the one to grow, and why the script reports the uncovered words
ranked by how often the episode says them.

## Growing it

    python3 scripts/build_eg_lexicon.py out/seg.txt --top 40 --out /tmp/next.tsv

The episode text is passed in and never stored in this repository; the show's scripts are not
public. Fill the middle column of the TSV it writes, append it, re-run the tests.

## The audio check

`examples/lexicon-sample.txt` is 68 words built from the failures the audits found (قعد، قلت، خبط،
ضلمة، طين، emphatic ض ظ ط ق). Rendered twice on the Edge `ar-EG-ShakirNeural` voice — once with the
lexicon, once without — and transcribed with the same ASR:

| render | words heard as the Egyptian pronunciation |
| --- | --- |
| without the lexicon | 66/68 (97.1%) |
| with the lexicon | 68/68 (100%) |

Both misses were the same word: «قلت» said as the written form instead of «قُولْت». That is a real
but small effect, because Edge is a large model that reads undiacritized Arabic well. The engine
that actually fails on this text is the Higgs Egyptian fine-tune; measuring it needs a GPU run
(`.github/workflows/higgs-tashkeel.yml` takes a lexicon path), not a CPU box.

## Sources

The word list is the show's own scripts — the text the episodes were written from, never a
message anyone typed. The Egyptian forms are written for this repository -- part of them by hand, part drafted
with a general-purpose language model's help and kept only when they passed the rules above -- and a single
word carries no one's speech: no sentence, instruction or remark of the owner's is stored here,
and nothing from him goes in without his explicit yes. `arz.wikipedia.org` (CC BY-SA 4.0) was read to cross-check which words are ordinary
Egyptian rather than one script's habit, and to rank the missing words by how often they are
actually written; no Wikipedia text is stored or shipped, only the
observation that a word is common. Nothing here comes from a song lyric, a video transcript or
anyone's personal data. See `NOTICE`.

## Verified and candidate: two files, two promises

`lexicon/eg-pron.tsv` holds readings that a reference confirmed. The reference is the Egyptian
front end's own output: `arz_rules` maps every letter, and its shipped lexicon plus its 100k
phonemised sentences give a reading for 84,654 words. An entry is *verified* when the vowels we
write produce the same vowel sequence as that reference. Where they disagreed, the reference won:
688 lines were rewritten from it.

`lexicon/eg-pron.unverified.tsv` holds the other kind. A word that no reference covers still gets
a reading — from a language model or from a person — but nothing has confirmed it. Keeping it in
the same file would have made "checked" and "plausible" look alike, so it lives apart and is
never merged on its own:

```python
lexicon.load()                        # verified only
lexicon.load(include_unverified=True) # verified first, candidates fill the gaps
```

A candidate line never overrides a confirmed one. When a bigger reference confirms a candidate,
the line moves into `eg-pron.tsv` and leaves the candidate file.

Two things this does not claim. A verified line is verified against *one* reference, not against
a speaker: the reference itself is a model's reading of Egyptian, and 1,698 entries still differ
from it in ways no rule could settle, so they are held rather than rewritten. And nothing here
was judged by ear: the earlier attempt to check readings by synthesising them and listening back
measured the voice, not the dictionary.

## Left to the engine: the plain layer

Some words cannot be vocalised honestly in this format. The written form carries a vowel letter
(ا و ي ى) where the reference says the vowel is short: `دا` is "da", `نفسي` is "nafsi", `حاجات`
has a short a where the writing shows a long one. Stripping the marks leaves the same letters, so
the only way to write those words truthfully is to write no marks at all.

`lexicon/eg-pron.plain.tsv` is that layer. Each line is the word twice: the written form, then the
same form as its "spoken" value, because there is nothing to add. The loader reads it at the
lowest precedence of all, so a word with a verified reading always wins. In a render the engine
then reads the word from plain text, the way it reads any word the lexicon does not carry. A
wrong mark is read out loud; a plain word is not.

## English inside an Egyptian sentence

An English word in the middle of an Egyptian line is not a translation problem, it is a
pronunciation problem: every engine here is an Arabic engine. Handed `test`, the Arabic front end
either spells the word out letter by letter or asks for an English phonemiser that may not be
installed; handed `تِست`, it says "test" with an Egyptian accent, which is what a narrator does
with a foreign word anyway.

`lexicon/en-pron.tsv` is that mapping, generated from CMUdict (BSD-2-Clause, see `NOTICE`) by
`scripts/build_en_lexicon.py`: 125,923 words, each one's first pronunciation written as Arabic
letters, with the vowel marks that force the reading. The letters were checked against the same
forked espeak-ng the dialect layers were checked with (`-v ar -q --ipa`): ڤ and چ come out as
nothing at all, so v is written ف and tʃ is written تش.

It is merged at the lowest precedence, so a word written by hand in `eg.tsv` wins over it, and it
is matched with a Latin word boundary of its own, so `test` is not found inside `testing`. A Latin
word the file does not have is left exactly as it is and reaches the engine unchanged: the
engine's own English phonemiser is the fallback, and `scripts/setup_tinyvoca.sh` installs the data
it needs. Nobody has listened to the 125,923 lines. A word whose English pronunciation matters in
an episode belongs in `eg.tsv`, written by hand.
