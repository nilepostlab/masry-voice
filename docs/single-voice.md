# One voice from licensed data

The show needs a voice with no daily quota. The one dataset that would give exactly the
Sadaltager timbre is our own published episodes, and that audio is Google Gemini TTS output:
training on it is what Google's terms forbid, and the files carry SynthID. So the voice has to
come from audio we are allowed to train on.

## The pick

`scripts/pick_speaker.py` ranks the speakers we already hold (CC-BY-4.0, omnilingual + FLEURS):

```bash
python scripts/pick_speaker.py --manifest data_legal/manifest_tagged.csv --top 6
```

| speaker | hours | clips | colloquial share |
|---|---|---|---|
| spk05 | 0.95 | 144 | 87% (0.83 h) |
| spk03 | 1.00 | 148 | 77% (0.77 h) |
| spk06 | 0.97 | 149 | 78% |
| spk14 | 0.76 | 135 | 91% (0.69 h) |

`spk05` is the largest colloquial speaker we have. Gender is not recorded in the manifest;
listen before casting it.

## The run

Same notebook, one environment variable:

```python
import os
os.environ["TV_SPEAKERS"] = "spk05"
os.environ["TV_STEPS"] = "12000"
os.environ["TV_GAN_START"] = "4000"
```

Steps are not the same currency here as in the 60-voice run. 0.95 h is about 214,650 frames and a
batch is 9,000 frames, so one pass over the data is ~24 steps:

| steps | passes over the data | note |
|---|---|---|
| 6,000 | ~250 | where the first listenable sample usually is |
| 12,000 | ~500 | the run to start with |
| 25,000 | ~1,050 | the 60-voice default; on one hour this is overfitting |

`TV_GAN_START` has to move with it: the default 8,000 would land after the last step, and a run
that never turns the adversarial half on comes out blurred.

Everything keys off the suffix, so the run cannot overwrite the 60-voice run:

| artifact | 60 voices | one voice |
|---|---|---|
| parquet | `tv_data/small` | `tv_data/small-spk05` |
| features | `features-small` | `features-small-spk05` |
| annotations | `annotations-small` | `annotations-small-spk05` |
| run | `small/runs-base` | `small/runs-base-spk05` |
| scores | `runs-base/scores.jsonl` | `runs-base-spk05/scores.jsonl` |

Training time is set by steps, not by hours of audio: 25,000 steps is roughly 2 to 4 hours on a
T4 either way, first checkpoint around 10 to 15 minutes in.

## What 0.83 hours buys

A speaker embedding, not a dialect model: it gives the show one consistent Egyptian voice with
no quota. Anything more (a second character, a regional accent) is another speaker embedding,
trained on audio that has to come from a real speaker with permission.
