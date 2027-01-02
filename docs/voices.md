# Voices

## Approval before use

A voice goes into an episode only after the show's owner has heard a short sample and said yes.
This is a rule of the show, not a technical limit: a voice is a casting decision, and casting is
his. Candidates are labelled as candidates until then. Send samples in one message, not one per
voice.

الأصوات: مفيش صوت جديد يدخل حلقة قبل ما صاحب الشو يسمع عينة ويوافق. الصوت قرار كاستنج، والكاستنج بتاعه.

## What is genuinely a different voice

| engine | count | notes |
|---|---|---|
| tiny-voca | **2** | `arzcs_male`, `arzcs_female`. Two 192-number speaker embeddings in the checkpoint. Nothing else is a different person. |
| VoiceTut-TTS | **15** | Abdelrahman, Aly, Abdullah, Kamal, Hossam, Mohamed, Omar, Sayed, Zaki / Asmaa, Esraa, Hanan, Sarah, Yasmin, Omnia. Each ships its own reference clip; `masry-voice voices --engine voicetut` prints the list the installed version actually has. |
| edge | 2 | Microsoft `ar-EG` neural voices. Correct and unlimited-ish, flatter delivery. |
| KemeTone | **1** | `kemetone`. Female, Cairene, CPU-only, Apache-2.0, 82M. One speaker and no cloning. |
| Chatterbox | 1 + cloning | `default` (the checkpoint's own voice), or a path to a 6-10 s reference clip. MIT, `oddadmix/lahgtna-chatterbox-v1`. |
| Gemini (`gemini-3.8-flash-tts`) | 30 studio voices | `Sadaltager` is the one the show was recorded with. Your own API key, your own quota, paid per audio token. |

## Rejected after listening

| engine | heard | verdict |
|---|---|---|
| VoiceTut-TTS | Mohammed and Yasmin, same 46-word episode text, 20.4 s and 15.4 s | **Rejected by the show's owner, 2 Jan 2027: «مش تمام فيهم عيوب».** Not to be used, and not to be re-proposed as the cast engine. |

Both samples scored high against the script (91.1% and 88.9% word match under whisper-medium),
and the owner still heard defects. That is the whole point of the listening rule above: a
number from a scorer is not an ear. Keep the samples for reference; do not render episodes
with this engine.

## Derived variants (labelled, not sold as a cast)

You can interpolate tiny-voca's two embeddings along the male→female axis. The timbre moves;
the person does not. Measured with a crude autocorrelation on a test line:

| variant | median F0 |
|---|---|
| arzcs_male | 125 Hz |
| arzcs_male_deep (-0.30 axis) | 124 Hz |
| arzcs_male_light (+0.35 axis) | 128 Hz |
| arzcs_female | 222 Hz |
| arzcs_female_low (-0.40 axis) | 212 Hz |

Listeners describe them as the same two people. Do not ship them as eight characters.

## Cloning

VoiceTut and Lahgtna v3 both clone from a few seconds of reference audio. If you clone a real
person, get their permission. If you clone a synthetic voice from another service, check that
service's terms first — that is usually where the line is.
