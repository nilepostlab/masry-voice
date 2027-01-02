# Every workflow

Thirty-four files in `.github/workflows/`. Each one is a job you can start from the
Actions tab, and this page says what it does and what it needs. Generated from the
files themselves by `scripts/build_index.py`.

| workflow | what it does | trigger | secrets |
| --- | --- | --- | --- |
| `artifact-sweep.yml` | Artifacts on a public repo are public downloads. An episode's audio sitting in an artifact for ninety days is an unpublished episode anyone can take, so nothing here keeps its arti | schedule, workflow_dispatch | GITHUB_TOKEN |
| `asr-check.yml` | Is faster-whisper good enough on Egyptian Arabic to be the thing that scores every sample? Measured against human reference transcripts, not against another ASR: FLEURS ships the t | workflow_dispatch | — |
| `audit-chunks.yml` | — | workflow_dispatch | — |
| `chatterbox-clone.yml` | Chatterbox (MIT, 0.5B) cloning a voice from a reference clip, on a runner. Two jobs: the sample the show's owner listens to, and an episode-sized render that reports the wall clock | workflow_dispatch | — |
| `chatterbox-episode.yml` | One episode, rendered by twenty runners at once. Chatterbox on a CPU runner runs about eleven times slower than real time, so a 74-minute episode is thirteen hours of CPU: too long | workflow_dispatch | — |
| `ci.yml` | — | push, pull_request | — |
| `clone-strong.yml` | The strongest open models that do zero-shot cloning, all fed the same 60 s reference of the show's own published voice, all rendering the same test clip on a free CPU runner. Habib | workflow_dispatch | — |
| `cluster-speakers.yml` | FLEURS has no speaker ids, so its hours sit under one label. This embeds every clip with ECAPA and clusters them, then rewrites the manifest with real speakers and reports the hour | workflow_dispatch | — |
| `edge-probe.yml` | Does the free edge-tts voice work from a GitHub runner, at the pace the show settled on, and does it refuse or throttle anywhere? Ten runners, ten different machines, IPs and regio | workflow_dispatch | — |
| `edge-reliability.yml` | A sample that sounded good is not a guarantee. This asks the two questions a show depends on: repeat  - does a 2000-character text finish five times in a row, and what does a retry | workflow_dispatch | — |
| `episode-audit.yml` | — | workflow_dispatch | — |
| `higgs-bestof.yml` | The cleanest take of each chunk, not the cleanest whole render. The same chunk text rendered twice does not fail in the same place: the error moves with the | workflow_dispatch | — |
| `higgs-bulk.yml` | The runner pool gives a handful of concurrent jobs, not two hundred. So each job loads the 15 GB model once and renders a whole slice of chunks, one take each: thirty chunks for on | workflow_dispatch | — |
| `higgs-chunks.yml` | The production shape: the episode text is cut into chunks, and every chunk is rendered by its own runner in its own process. That is what keeps a 4 B model inside 16 GB, and it is  | workflow_dispatch | TAOON_TEXT |
| `higgs-long.yml` | The Egyptian 4 B checkpoint on the first few real minutes of the show, at its own speed, measured. The text comes from the TAOON_TEXT secret: it is the show's own script, and that  | workflow_dispatch | TAOON_TEXT |
| `higgs-matrix.yml` | Every question about the Egyptian 4 B checkpoint, one case per runner: speed, diacritics, hard letters and Egyptian names, neutral speech, and the same line on three machines. | workflow_dispatch | — |
| `higgs-tashkeel.yml` | The production recipe: the episode text from a secret, the hand diacritics applied to the hard words only, Higgs with the frame cap, and whisper large-v3 checking what was actually | workflow_dispatch | TAOON_TEXT |
| `legal-data.yml` | The voice dataset, built only from corpora whose licence allows commercial use. Nothing rendered by a commercial TTS, nothing scraped from a platform, no YouTube. | workflow_dispatch | — |
| `letters-compare.yml` | One sentence, four ways: the emphatic letters ض ظ ق, judged by ear and by whisper large-v3. | workflow_dispatch | — |
| `lexicon-report.yml` | The dictionary grows with each episode. This runs the coverage report on the episode text that lives in the secret, and uploads the words the dictionary is still missing, ranked by | workflow_dispatch, schedule | TAOON_TEXT |
| `pron-bench.yml` | Six words that came out wrong, said four ways: the clone as written, the clone with the hard word pointed, the network voice as written, the network voice with the same pointing. E | workflow_dispatch | — |
| `pron-suite.yml` | Twelve tests on six words, cut into one file with the labels spoken. The file is built from segments made by several jobs — including the same clip on three different runner images | workflow_dispatch | — |
| `render-gemini.yml` | The same model and voice the show was recorded with (gemini-3.8-flash-tts, Sadaltager), called from a runner with the project's own API key instead of | workflow_dispatch | GEMINI_API_KEY |
| `render.yml` | A whole episode, or a measured slice of one, on a free public-repo runner: 4 CPU cores, 16 GB RAM, no GPU, no quota, no key. | workflow_dispatch | HF_TOKEN |
| `scorecard-baseline.yml` | The number the whole comparison hangs on, produced without a GPU: our own tiny-voca says the twenty scorecard sentences, and the same ASR that will judge every other voice judges i | workflow_dispatch | — |
| `silma-bench.yml` | The other Apache-2.0 candidate on the same six words. SILMA is 150M parameters and clones from a short reference; its page promises MSA fluency, which is the open question for an E | workflow_dispatch | — |
| `train-cpu.yml` | tiny-voca training on a free 4-vCPU GitHub runner. Free and unlimited on a public repo; a job is capped at 6 hours, so the run is split into jobs: | workflow_dispatch | — |
| `train-probe.yml` | How long one training step actually takes on a free CPU runner, measured rather than guessed. A fine-tune is one training step repeated, so the step is the number that decides feas | workflow_dispatch, push | — |
| `vits-cpu.yml` | The VITS baseline, started on a free CPU runner in parallel with the GPU work. What it answers: seconds per training step on real audio with our exact model shape, which is the | workflow_dispatch | — |
| `vits-probe.yml` | How long one VITS training step really takes on a free CPU runner, measured on the model we would actually train (Coqui VITS, character input, 24 kHz, small-ish) rather than guesse | workflow_dispatch | — |
| `voice-bench.yml` | Thirty studio voices, one paragraph, every pronunciation error counted. Each voice is its own job: it renders the paragraph, transcribes its own audio with whisper | workflow_dispatch | BENCH_TEXT, GEMINI_API_KEY |
| `voicetut-sample.yml` | see docs/voices.md). Do not wire it into an episode or a cast. One sample from VoiceTut-TTS on the same episode text Higgs renders, so the two can be heard | workflow_dispatch | — |
| `voicetut-score.yml` | see docs/voices.md). Do not wire it into an episode or a cast. Score wavs that already exist in another run's artifact. No synthesis here: a 46-word sample took | workflow_dispatch | GITHUB_TOKEN |
| `word-diff.yml` | What exactly did the model say wrong? The rendered chunks of a previous run, joined, transcribed with whisper large-v3, and compared word by word against the script. | workflow_dispatch | TAOON_TEXT |
| `yt-cc-probe.yml` | How many hours of Egyptian dialect speech actually exist on YouTube under a Creative Commons licence. Measured, not estimated: every candidate video is asked for its licence field  | workflow_dispatch | — |
