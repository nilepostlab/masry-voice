# «بعد نص الليل» — sound design sheet

> The rules below are the pipeline's defaults. `DUCK_DB = 25` in `src/masry_voice/mix.py` is the
> same number this sheet asks for. The renderer warns when a piece carries more effects than the
> budget for its length: ten an hour, and never fewer than three. If you change one, change both.

How the library is meant to be used, scene by scene. Levels assume a voice at -16 LUFS.

## The rule that matters (revised after the first listen)
The first demo put a -28 LUFS bed under a -16 LUFS voice and the show's owner heard it as louder
than the voice, and as decoration rather than place. The rule now:

1. **Under narration the bed is close to silent** — around 25 dB below the voice, i.e. audible only
   in the pauses. He should hear a person talking, not a sound library. In calm passages the bed
   can drop out entirely.
2. **Effects are event-driven.** An effect goes in when something happens in the story — a door
   opens, an envelope is opened, someone arrives, a body is found. If the line is only telling,
   it stays clean.
3. **Match the room to the scene, not the mood.** A doctor's office in Cairo at night is room tone
   and a muffled street, not village crickets. Getting this wrong is what makes a mix sound canned.

On phone speakers the 1-3 kHz band is all the listener has, so a bed that is loud there eats the
words even when the meters look fine.

## Scene -> bed
| scene | bed | what to add |
|---|---|---|
| قرية بالليل / بيت فلاح | `bed_village_night` | distant dog, water drip, wind gust on a line change |
| غيط قصب / حقول | `bed_sugarcane` | footsteps on dirt, wind gust |
| طريق صحرا / سفر | `bed_desert_road` | sub-boom on cuts, tension drone for long stretches |
| شقة قديمة / أوضة | `bed_flat_interior` | door creak, footsteps on wood, match |
| مدافن / مقابر | `bed_cemetery` | heartbeat, distant call, wind gust, muffled scream |
| مطر / فيضان | `bed_rain_flood` | door slam, water drip, footsteps on stone |
| سوق / شارع | `bed_market_egypt` | crowd distant under dialogue, door slam off-screen |
| ناس بعيد | `bed_crowd_distant` | use under any of the above when the scene should feel populated |

## Effect grammar
- **Door slam** — only on a cut or a hard line. It is a full stop, not decoration.
- **Door creak** — before something is revealed, never after. 3.8 s is long; cut it in at 1.5 s.
- **Footsteps** — match the surface and the shoes: dirt for fields, stone for the health ministry
  and the morgue, wood for houses. Five steps is one phrase; do not loop it.
- **Heartbeat** — 60 bpm, use for 10-20 s maximum, and never under a line that is already loud.
  It stops being tension and becomes a metronome after about 20 s.
- **Distant call** — place it in a gap, low. It works because it is unintelligible.
- **Match** — a scene-starter. One per episode is enough.
- **Sub-boom** — transitions only, and only when the cut is a jump in time or place.
- **Tension drone** — under monologue when nothing else is happening; it fills the room without
  asking for attention. Keep it 6 dB under the bed.

## Per-episode budget (what the ear tolerates)
An hour-long episode: 2-3 beds, one bed change per act, and roughly 6-10 effects total — one per
real event, not one per minute. Sparser than instinct suggests. The voice is the show; the
ambience is the room it happens in.

## What is not covered yet
- Gravel and wet-ground footsteps.
- A crowd that is specifically a funeral, a mosque courtyard, or a hospital corridor.
- Any animal except the distant crowd recording: no dogs, no donkeys, no birds of the Delta.
- Nothing has been checked by ear. All of this is measured, and the mix decisions above are the
  ones I would defend on a meter, not the ones a listener has approved.
