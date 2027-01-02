# masry-voice · صوت مصري

**A pipeline that turns a written Egyptian Arabic script into a finished episode:** narration in a
chosen voice, numbers spoken correctly, ambience and effects underneath, one mixed master.

**خط إنتاج بيحوّل سكربت مكتوب بالمصري لحلقة جاهزة:** تعليق بصوت مختار، أرقام منطوقة صح،
خلفية صوتية ومؤثرات، وملف نهائي واحد.

**Published, not open source.** The code is here to be read, studied and run for yourself, and
that is all the licence gives: commercial use, redistribution, and training or evaluating a model
on this material need written permission. [LICENSE](LICENSE) has the terms in full; NOTICE and
[THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md) have the third-party ones, with the full text of
every licence reproduced, and [docs/licensing.md](docs/licensing.md) has the models this pipeline can
drive carry licences of their own. If you are looking for something to build a product on, this is
not it.

The default engines need no paid service, no API key and no quota of ours, and the pipeline runs
on a CPU. `--engine gemini` is the exception: your own key, your own bill (see
[docs/engines.md](docs/engines.md)).

**▶ Hear it first:** [docs/audio/sample-episode.mp3](docs/audio/sample-episode.mp3) — 25 seconds
rendered by this pipeline from [examples/ep01_after_midnight.txt](examples/ep01_after_midnight.txt):
two voices, the year spoken as «ألف وتسعمية وواحد وتلاتين», a bed 25 dB under the narration, and
two effects where the story has an event. It is the only audio in the repository, it is our own
output, and none of the ambience library is committed — that is downloaded or rebuilt.

**اسمع قبل ما تسطّب:** [الرابط فوق](docs/audio/sample-episode.mp3) ٢٥ ثانية من خط الإنتاج نفسه —
صوتين، والسنة منطوقة صح، وخلفية هادية تحت الكلام، ومؤثرين عند حدثين. الملف الوحيد الصوتي في الريبو.

---

**Contents:** [Hear it](#hear-it-first--اسمعها-الأول) · [Why](#why-this-exists--ليه-المشروع-ده-موجود) · [Requirements](#requirements--المتطلبات) · [Quick start](#quick-start--التشغيل-السريع) · [Script format](#the-script-format--شكل-السكربت) · [Voices](#voices--الأصوات--read-this-before-you-plan-a-cast) · [Limits](#what-it-cannot-do-yet--اللي-لسه-مش-بيعمله) · [Mix rules](#mix-rules--قواعد-المكس) · [One voice](#one-character-one-voice--الشخص-الواحد-بصوت-واحد) · [Lexicon](#pronunciation-lexicon--قاموس-النطق) · [Assets](#ambience-and-effects--الخلفية-والمؤثرات) · [Pipeline](#how-it-fits-together--إزاي-بيشتغل) · [Tests](#tests--الاختبارات) · [Licence](#licence--الترخيص)

## Why this exists · ليه المشروع ده موجود

Small Egyptian TTS models get numbers wrong inside a sentence. Not because the words are
missing, but because a number sitting in the middle of a sentence gets welded into its
neighbours and comes out mangled. Read alone, the same number is fine.

Two things fix it, and both are in this repo:

1. **Numbers are written out in spoken Egyptian before synthesis** — `١٩٣١` becomes
   `ألف وتسعمية وواحد وتلاتين`, `١٢:٣٠` becomes `اتناشر وتلاتين`, `٥٠٪` becomes `خمسين في المية`.
2. **Every numeral is cut out and read as its own utterance**, then rejoined with a 30 ms
   equal-power crossfade and no silence. The cut is inaudible; the number is correct.

That rule was chosen by ear, not by a metric. A word-error metric cannot see this bug: an
automatic transcriber guesses the number from the sentence around it and writes `1931` whether
the audio said it properly or mumbled it. Judge the output with your ears.

المشكلة إن الأرقام جوه الجملة بتتلخبط. الحل هنا حاجتين: الأرقام بتتكتب بالكلام قبل التوليد،
وكل رقم بيتقرا لوحده وبيترجع بدمج ٣٠ مللي ثانية بدون سكوت. القاعدة دي اتاختارت بالسمع مش بالأرقام،
لأن أي أداة تفريغ بتخمّن الرقم من الجملة حواليه ومش بتسمع الفرق.

---

## Requirements · المتطلبات

- Python 3.10 or newer.
- `ffmpeg` on the PATH: the ambience library is built with it.
- For the default CPU engine, `cmake` and a C toolchain, to build the forked espeak-ng.

```bash
sudo apt install -y ffmpeg cmake build-essential        # Debian / Ubuntu
```

`scripts/setup_tinyvoca.sh` downloads and compiles the forked espeak-ng, so it is pinned to one
revision of the model repo and refuses to build if the download lands anywhere else. Bumping that
pin is a deliberate change you can read in the diff.

For reproducing the exact versions our CI uses, `requirements-lock.txt` pins them. It is there to
reproduce a build, not to constrain you: the package itself asks for version ranges in
`pyproject.toml`, with an upper bound on each major version so a new major cannot break it silently.

## Quick start · التشغيل السريع

```bash
git clone https://github.com/nilepostlab/masry-voice && cd masry-voice

python3 -m pip install -e .                  # the package and its core dependencies
python3 -m pip install -r requirements.txt   # the engines: torch (~2 GB) and edge-tts

bash scripts/setup_tinyvoca.sh               # builds the forked espeak-ng + fetches the 5.7M model
export ARZ_ESPEAK_ROOT="$PWD/build/espeak-arz"

python -m masry_voice.cli assets             # build the 25 ambience/effect files (stand-ins without sources)
python -m masry_voice.cli render examples/ep01_after_midnight.txt -o out/ep01.wav \
    --voice-map "elder=arzcs_female"         # the example has two speakers; the default engine has two voices
```

`masry-voice` is the same command, installed by `pip install -e .`:

```bash
masry-voice render examples/ep01_after_midnight.txt -o out/ep01.wav --voice-map "elder=arzcs_female"
```

Without the map the render still works, but every line comes out in the narrator's voice and the
log says so: `! no voice for speaker 'elder' — using 'arzcs_male'`.

That is the whole thing: **one command renders an episode.**

```
script: 4 lines, 1 beds, 2 effects
  [   0.00s] narrator   في أول الليل، قعدنا على السطوح نعدّ النجوم ونتكلم على حاجات ما حصلتش.
  [   7.10s] narrator   في ساعة واحدة، طفينا ١٨ قنديل، وقفلنا كلهم قبل الفجر.
  [  13.56s] elder      قال لي: اللي يسمع صوت المطر على الشباك بالليل، ما يقفلش الباب.
  [  18.85s] narrator   وفي الليلة التالتة، سمعنا المطر...
wrote out/ep01.wav  24.9s
```

### Try it before building anything · جرّبه من غير ما تبني حاجة

The `edge` engine is network-only: no model, no build, no key.

```bash
python3 -m pip install -e . edge-tts
python -m masry_voice.cli assets
python -m masry_voice.cli render examples/ep01_after_midnight.txt \
    --engine edge --voice ar-EG-ShakirNeural --voice-map "elder=ar-EG-SalmaNeural" -o out/ep01.wav
```

It reaches Microsoft's public read-aloud endpoint through the unofficial `edge-tts` client, so
treat it as a way to try the pipeline, not as a service with a promise behind it: read Microsoft's
terms before you put it in a published show. The local engines keep the audio on your machine;
their model is fetched once, on first use.

### One line, for a voice reply · سطر واحد

```bash
python -m masry_voice.cli say --text "أهلاً، الحلقة جاهزة" -o out/reply.wav
```

No bed, no effects, no padding: one line at the model's own 24 kHz, numbers spoken out, the
lexicon applied, peak limited to 0.95. `--text-file` reads the line from a file instead, and
`--speed 1.1` quickens the pace — the default 1.0 is the model's own. Measured on that line:
2.02 s at 1.0, 1.85 s at 1.1, 2.26 s at 0.9.

---

## The script format · شكل السكربت

```
# anything starting with "# " is a comment

[amb: bed_village_night 0.28]      # a bed, level 0..1, starts here and runs to the end

#speaker: narrator                 # switch voice for the lines below
في أول الليل، قعدنا على السطوح نعدّ النجوم ونتكلم على حاجات ما حصلتش.

[sfx: fx_door_creak]               # a one-shot effect at this point in the timeline

[pause: 1.5]                       # hold a beat, in seconds; a bare [pause] holds the scene pause

#speaker: elder
قال لي: اللي يسمع صوت المطر على الشباك بالليل، ما يقفلش الباب.
```

### What the front end does with a number · الأرقام

Everything below is written out before any model sees it, and each numeral is then read as its
own utterance.

| written | spoken | note |
|---|---|---|
| `١٩٣١` | ألف وتسعمية وواحد وتلاتين | years included |
| `٥٠٠٠٠` | خمسين ألف | 3 to 10 take the plural: `٣٠٠٠` → تلاتة آلاف |
| `٣.٥` | تلاتة فاصلة خمسة | decimals |
| `٥٠٪` | خمسين في المية | the sign stays with its number through the cut |
| `٣-٥` | تلاتة إلى خمسة | a hyphen between two numbers is a range |
| `١٢/٥` | الاتناشر من الخامس | a date |
| `١٢:٣٠` | اتناشر وتلاتين | a time |
| `-٥` | سالب خمسة | a minus glued to its number |
| `١٩٩٠ م.` | … ميلادي | and `ق.م` is قبل الميلاد |
| `و١٨` | وتمنتاشر | a proclitic stays on the number |

Two limits worth knowing: `٣/٤` is read as a date, not as three quarters, and a two-digit year
(`١٢/٥/٣١`) is read as the number thirty-one. Write those out if the reading matters.

A cue line the parser does not recognise is reported and skipped, never read aloud, and the same
goes for a level outside 0..1 or a speaker with no voice: the render says so and carries on.

Map speakers to voices on the command line:

```bash
python -m masry_voice.cli render ep.txt -o out/ep.wav \
    --voice arzcs_male --voice-map "elder=arzcs_female,host=arzcs_male"
```

---

## Voices · الأصوات — read this before you plan a cast

| engine | voices | where it runs |
|---|---|---|
| `tinyvoca` (default) | **2 trained speakers**: `arzcs_male`, `arzcs_female` | CPU, ~38x realtime on one core, Apache-2.0 |
| `kemetone` | 1: `kemetone` (Cairene, female) | CPU, 0.55x realtime on 2 cores, Apache-2.0 |
| `chatterbox` | 1 built-in, or a clone from 6-10 s of reference audio | GPU, or a slow CPU, MIT |
| `edge` | `ar-EG-ShakirNeural`, `ar-EG-SalmaNeural` | network, no key, no GPU |
| `gemini` | 30 studio voices, `Sadaltager` among them | network, **your API key, billed per audio token** |
| `voicetut` | 15 built-in Egyptian voices + cloning | **rejected after listening, 2 Jan 2027** |

Measured here rather than quoted: 282 s of narration rendered in 7.5 s on one core
(`python -m masry_voice.cli say --text-file`), and the same line at `--speed 1.0 / 1.1 / 0.9`
comes out 2.02 / 1.85 / 2.26 s. A faster machine gets more; a laptop on battery gets less.

**Casting rule:** a voice enters an episode only after the show's owner has heard a short sample
and approved it. Candidates are samples first; nothing unapproved goes out. See
[docs/voices.md](docs/voices.md).

**Honesty about the cast:** tiny-voca contains exactly two speaker embeddings. You can move
between them, and the result is a different timbre, but listeners hear the same two people. It
is not a cast of eight.

**`voicetut` is out.** The owner heard two of its voices on a real episode line and rejected
them («مش تمام فيهم عيوب»), so it is not the answer to the two-voice limit either. The route to a
real cast is the trained model: `tinyvoca` keeps one embedding per speaker, and a new speaker
or dialect is one more embedding, not a new engine. See [docs/voices.md](docs/voices.md).

الصدق في موضوع الأصوات: موديل tiny-voca فيه اتنين أصوات متدربين بس. أي تنويع تاني هو نفس الشخص
بصوت مختلف شوية. ومحرك `voicetut` اتجرّب واترفض بالسمع، فمش هو الحل. الطريق لطاقم حقيقي هو
الموديل المتدرب: كل متحدث أو لهجة = embedding زيادة، مش محرك جديد.

```bash
python -m masry_voice.cli voices            # what the default engine can say
python -m masry_voice.cli render ep.txt -o out/ep.wav
```

---

## What it cannot do yet · اللي لسه مش بيعمله

An honest list, so nobody plans a show around something that is not there.

- **Two voices, not a cast.** The default engine has two trained speakers, and the off-the-shelf
  engine that had 15 was rejected on listening. A real cast means training more speaker
  embeddings into tiny-voca, which needs a GPU.
- **Numbers are the only thing the front end really understands.** Diacritics are left to the
  model, punctuation does not shape prosody, and there is no SSML.
- **English is spelled from a dictionary, not listened to.** `lexicon/en-pron.tsv` gives an
  English word an Arabic spelling taken from CMUdict by rule, so it is said with an Egyptian
  accent. Nobody has listened to those 125,923 lines, and a word whose pronunciation matters
  belongs in `eg.tsv` by hand. A Latin word the file does not have reaches the engine as it is,
  which is safe but is the engine's own reading, not ours.
- **Effects are placed by hand.** The renderer will not find your events, and it will not choose a
  bed for a scene.
- **No resume.** One failed line fails the render; there is no partial-episode cache.
- **Only Linux is tested.** Nothing in the code is Linux-specific, but nothing else is tried.
- **Nothing has been judged by ear except the mix rule and the duck depth.** The library levels are
  measured with a meter.

## Mix rules · قواعد المكس

These are the defaults, and they are one config value each in `src/masry_voice/mix.py`:

| value | default | what it does |
|---|---|---|
| `DUCK_DB` | 25 | how far the bed drops under dialogue: audible only in the pauses, the number the sound design sheet asks for |
| `DUCK_FLOOR_DB` | -60 | below this the bed is silent rather than quiet |
| `SFX_GAIN` | 0.45 | effects sit under the voice, never over it |
| `SFX_DUCK_DB` | 6 | the bed steps back a little further while an effect plays |

`--duck-db 18` overrides the depth for one render if you want the bed more present. The full
rules, scene by scene, are in [docs/sound-design.md](docs/sound-design.md).

**Effects are events, not decoration.** The renderer warns above ten effects, the per-hour budget in the sheet. An `[sfx:]` line belongs where something happens in the
story — a door opens, the ground is closed, something lands. If a line has no event, it gets no
effect. The mixer will not invent one on a timer.

الصوت دايمًا بيكسب: الخلفية بتنزل ٢٥ ديسبل تحت الكلام وبترجع في السكتات، والمؤثرات بتيجي
عند حدث في الحكاية بس — مش زينة ومش على مؤقت.

## One character, one voice · الشخص الواحد بصوت واحد

A character must sound like the same person from the first line to the last. Two things make that
true here:

1. **The speaker embedding is fixed by the checkpoint**, one per voice name, and the renderer never
   mixes them.
2. **The sampler seed is pinned per character**: `voice_seed(voice)` hashes the name, so every line
   of that character draws from the same randomness in every run. Lines are read sentence by
   sentence so a long line and a short one do not drift apart with the sentence count.

Verified: `masry-voice voicecheck` renders the same lines twice in one process and the two renders
come back bit-identical (max sample difference 0.000000, correlation 1.000000). A second process
has not been measured, so this page does not claim it.

What is *not* fixed, and should not be: the model's intonation. Measured on one character, three
lines come out around 121-136 Hz median F0 — about two semitones of natural movement. If a
character ever sounds like a different person rather than a different mood, measure it:

```bash
python -m masry_voice.cli voicecheck --voice arzcs_male
```

It renders the same lines twice and prints F0, spectral centroid, and whether the two renders are
identical, so drift is a number instead of an argument.

## Pronunciation lexicon · قاموس النطق

Some words the model reads wrong however they are spelled normally. `lexicon/eg.tsv` is a
plain two-column file — written word, spelling to hand the phonemiser — applied before synthesis:

```
ميت	مَيِّت        # plain «ميت» is read "meet"; this spelling is read "mayyit"
```

Add a line whenever a word comes out wrong. No model change, no retraining, and the file is
readable by anyone who speaks the dialect. `--lexicon path.tsv` points at another file.

`lexicon/eg-pron.tsv` is the Egyptian dictionary proper: the words the episodes actually use,
vocalised the way they are said in the dialect, with a second reading where a word has one. It
grows most weeks, so the count lives in the file, and `scripts/build_eg_lexicon.py` prints it. The
files are merged in a fixed order (measured entries first), so the render reads the dictionary
without being told to. Words whose reference reading cannot be written without a mark the spelling
does not support sit in `lexicon/eg-pron.plain.tsv` with no marks at all, at the lowest precedence:
the engine reads them itself, which beats a mark we know is wrong. On the text of four written episodes it reached 83.5% of the
words on the measured run of 2 Jan 2027 (the table in `docs/lexicon.md` records its dictionary
size), against 4.2% for `eg.tsv` alone; the dictionary has
grown about four times since, and the coverage has not been measured again:

```
python3 scripts/build_eg_lexicon.py out/seg.txt --top 40 --out /tmp/next.tsv
```

That prints the coverage, then the words the episode says most often that the dictionary is still
missing, ready to fill in. `docs/lexicon.md` has the layers, the line format and the audio check.

The dictionary is published to be read, not taken: section 2 of `LICENSE` covers it together with
the code. Viewing and study are free; a personal non-commercial run is allowed; anything else,
commercial or not, needs written permission.

## Ambience and effects · الخلفية والمؤثرات

Nothing audio is stored in this repository. `assets/manifest.json` lists 25 files — 9 beds
(village night, sugarcane, desert road, old flat, cemetery, rain/flood, Egyptian souq,
distant crowd, street) and 16 effects (door slam, two door creaks, footsteps on dirt, stone and
wood, paper rustle, heartbeat, match, wind gust, water drip, tension drone, sub-boom, distant
call, muffled scream, synthetic match). Each entry carries what it is, its length, its sha256,
and where it came from.

**Two ways to build it.**

1. **The verified library** — `assets/sfx-build.sh` is the recipe script the library was built
   and checked with: every filter, every level, every fade, plus a loudness pass that puts each
   file at its target LUFS. Download the CC0 sources from the pages in the manifest, name them
   `<freesound-id>.wav` in one directory, then:

   ```bash
   python -m masry_voice.cli assets --src /path/to/sources
   ```

2. **Stand-ins, offline** — with no sources at all:

   ```bash
   python -m masry_voice.cli assets
   ```

   builds all 25 from noise and sine sources with the same names and lengths, so the pipeline
   runs end to end on a clean machine or in CI. They are stand-ins, not the verified files: the
   sha256 in the manifest will not match, and the CLI says "stand-in" for each one it writes.

Sampled files are **CC0** (public domain, commercial use fine, no attribution needed), with the
exact page where the licence was verified.

## How it fits together · إزاي بيشتغل

```
script.txt
   │  parse            lines, speakers, [amb:], [sfx:]
   ▼
normalize_eg          numbers, years, dates, times, percentages → spoken Egyptian
   │
   ▼
split_at_numbers      every numeral becomes its own utterance
   │
   ▼
engine.speak          tiny-voca / VoiceTut / edge, per speaker voice
   │
   ▼
join (30 ms xfade)    no silence, no seam
   │
   ▼
mix                   beds looped and ducked 25 dB under speech, effects placed, master -16 LUFS
   ▼
out/episode.wav       48 kHz stereo, peak limited
```

| file | what it does |
|---|---|
| `src/masry_voice/text.py` | Egyptian number and date normaliser |
| `src/masry_voice/script.py` | script parser and the numeral-cut rule |
| `src/masry_voice/render.py` | 30 ms equal-power crossfade join |
| `src/masry_voice/engines.py` | tiny-voca, VoiceTut, edge behind one interface |
| `src/masry_voice/mix.py` | beds, ducking, effects, loudness, master |
| `src/masry_voice/episode.py` | the pipeline that runs all of it |
| `src/masry_voice/assets_build.py` | builds the ambience/effect library |

---

## Tests · الاختبارات

```bash
python -m pytest -q
```

The number tests are the important ones: `١٩٣١ → ألف وتسعمية وواحد وتلاتين`,
`١٢:٣٠ → اتناشر وتلاتين`, `٥٠٪ → خمسين في المية`, `٣.٥ → تلاتة فاصلة خمسة`.

---

## Licence · الترخيص

**The trained models carry a registered canary.** A probe sentence with a fixed vocalisation,
held privately, proves where a model came from if one turns up outside this repository. The
sentence itself is not published here.

**One licence for all of it, and it is not an open-source licence.** The **masry-voice and
idea-to-publish licence, version 2.0** in
`LICENSE` covers the code, the workflows, the documentation and the pronunciation dictionary
together, on the same terms: reading and study are free, a personal non-commercial run is allowed,
and commercial use, redistribution, or training or evaluating any model on the material need
written permission from the copyright holder. Credit does not replace permission.
**ترخيص واحد للكل.** الكود والتوثيق والقاموس تحت نفس الشروط: القراءة والدراسة مجانًا، والتشغيل
الشخصي غير التجاري مسموح، والاستخدام التجاري أو إعادة التوزيع أو تدريب أي موديل على المادة محتاج
موافقة كتابية.

Third-party components and their licences are listed in `NOTICE`, and every source whose material
is stored here is set out in [THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md), with each licence
reproduced in full. Models and audio are
not bundled; each has its own licence and is fetched or rebuilt by the pipeline. `lahga-arz.tsv`
stays CC BY-SA 4.0 and the sampled ambience stays CC0: the licence says so in section 0, and it
does not change their terms.

The show's own process — eight roles from idea to publish — is documented in
[idea-to-publish](https://github.com/nilepostlab/idea-to-publish), under the same licence. Every sampled
ambience file is CC0, verified on its Freesound page, and `assets/manifest.json` records the page
and licence for each one.

The `edge` engine is not ours and not covered by this licence: it talks to Microsoft's public
read-aloud endpoint through the unofficial `edge-tts` client, with no key of ours.

Built for **بعد نص الليل**, an Egyptian story podcast.
