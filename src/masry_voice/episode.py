"""Script -> finished episode."""
from __future__ import annotations
import os
import numpy as np
from . import mix, render
from .script import Script, parse, read as read_script
from . import lexicon as lex

PAUSE_S = {"line": 0.35, "scene": 1.2}
SFX_BUDGET = 10        # effects per hour, from the sound design sheet
SFX_MIN_BUDGET = 3     # a short piece still gets a few events


def effect_budget(seconds: float) -> int:
    """How many one-shot effects this length of episode may carry before the renderer complains.

    A pure function so the per-hour rule can be tested at an hour, not only at the four seconds a
    test can afford to render: the sheet budgets ten an hour, and a short piece still gets three.
    """
    return max(SFX_MIN_BUDGET, round(SFX_BUDGET * (seconds / 60) / 60))


def build(script: Script, engine, voices: dict[str, str], assets_dir: str,
          log=print, lexicon_path: str | None = None,
          duck_db: float | None = None, dialect: str | None = None) -> tuple[np.ndarray, list[dict]]:
    """Render every line, place beds and effects, return (master, timeline).

    Mix rule (his ear, 31 Dec 2026): the voice wins. The bed sits well under dialogue —
    DUCK_DB below its own level — and returns in the gaps. Effects land only where the
    script has an event, never on a timer.
    """
    if not voices:
        raise ValueError("no voices: pass at least a narrator, e.g. {'narrator': 'arzcs_male'}")
    table = lex.load(lexicon_path, dialect=dialect)
    warned: set[str] = set()
    timeline, t = [], 0
    parts: list[np.ndarray] = []
    amb: list[tuple[float, str, float]] = []   # (start time, asset, level)
    for cue in script.cues:
        if cue.kind == "amb":
            amb.append((t, cue.name, cue.level))   # starts here, runs to the end
            continue
        if cue.kind == "sfx":
            timeline.append({"kind": "sfx", "name": cue.name, "at": round(t, 2), "level": cue.level})
            continue
        if cue.kind == "pause":
            seconds = PAUSE_S["scene"] if cue.seconds is None else cue.seconds
            gap = int(render.SR * seconds)
            timeline.append({"kind": "pause", "at": round(t, 2),
                             "duration": round(gap / render.SR, 2)})
            parts.append(np.zeros(gap, dtype=np.float32))
            t += gap / render.SR
            continue
        voice = voices.get(cue.speaker)
        if voice is None:
            voice = voices.get("narrator", next(iter(voices.values())))
            if cue.speaker not in warned:
                warned.add(cue.speaker)
                log(f"  ! no voice for speaker {cue.speaker!r} — using {voice!r}; "
                    f"add --voice-map {cue.speaker}=<voice>")
        log(f"  [{t:7.2f}s] {cue.speaker:10s} {cue.text[:60]}")
        wave = render.render_line(engine, cue.text, voice, lexicon=table)
        timeline.append({"kind": "line", "speaker": cue.speaker, "voice": voice,
                         "at": round(t, 2), "duration": round(len(wave) / render.SR, 2)})
        parts.append(wave)
        t += len(wave) / render.SR
        gap = int(render.SR * PAUSE_S["line"])
        parts.append(np.zeros(gap, dtype=np.float32))
        t += gap / render.SR
    speech = np.concatenate(parts) if parts else np.zeros(render.SR, dtype=np.float32)

    # one-shot effects first, so the bed can duck under them too. An effect on the last line
    # still has to be heard, so the timeline grows to fit the last one.
    placed = []
    for ev in timeline:
        if ev["kind"] != "sfx":
            continue
        path = os.path.join(assets_dir, ev["name"] if ev["name"].endswith(".wav") else f"{ev['name']}.wav")
        if not os.path.exists(path):
            log(f"  ! missing sfx {ev['name']} — skipped")
            continue
        level = ev.get("level", mix.SFX_LEVEL_REF)
        placed.append((int(ev["at"] * render.SR), mix.load_asset(path) * mix.sfx_gain(level)))

    total = max([len(speech)] + [start + len(snd) for start, snd in placed])
    if total > len(speech):
        speech = np.pad(speech, (0, total - len(speech)))
    sfx_mix = np.zeros(total, dtype=np.float32)
    for start, snd in placed:
        end = min(total, start + len(snd))
        sfx_mix[start:end] += snd[:end - start]

    # beds underneath
    bed_mix = np.zeros(total, dtype=np.float32)
    for at, name, level in amb:
        path = os.path.join(assets_dir, name if name.endswith(".wav") else f"{name}.wav")
        if not os.path.exists(path):
            log(f"  ! missing bed {name} — skipped (run `masry-voice assets`)")
            continue
        start = int(at * render.SR)
        if start >= total:
            log(f"  ! bed {name} starts after the last line — skipped")
            continue
        b = mix.bed(mix.load_asset(path), total - start)
        bed_mix[start:] += b * float(level)
    if bed_mix.any():
        # the voice wins: the bed drops DUCK_DB under dialogue and comes back in the gaps
        duck_against = speech.copy()
        if sfx_mix.any():
            duck_against = np.maximum(duck_against, sfx_mix / max(mix.SFX_GAIN, 1e-6) * 0.5)
        bed_mix = mix.duck(bed_mix, duck_against, depth_db=duck_db if duck_db is not None else mix.DUCK_DB)

    n_sfx = sum(1 for ev in timeline if ev["kind"] == "sfx")
    minutes = len(speech) / render.SR / 60
    budget = effect_budget(len(speech) / render.SR)
    if n_sfx > budget:
        length = f"{len(speech) / render.SR:.0f} s" if minutes < 1 else f"{minutes:.0f} min"
        log(f"  ! {n_sfx} effects in {length} — the sound design sheet budgets about {SFX_BUDGET} "
            f"an hour, so {budget} for this length. Effects are events; if the line is only "
            f"telling, leave it clean.")

    master = speech + bed_mix + sfx_mix
    master = mix.loudness_normalize(master)
    # render_line() already refuses a bad waveform per line, so this is the second line of defence:
    # a non-finite sample that gets past it turns into silence in the PCM16 write, i.e. a hole in a
    # finished episode that nothing else reports.
    if not np.isfinite(master).all():
        bad = int((~np.isfinite(master)).sum())
        raise render.BadWaveform(f"the master has {bad} non-finite sample(s); nothing was written")
    return master, timeline


def run(script_path: str, out_path: str, engine, voices: dict[str, str],
        assets_dir: str = "assets/audio", log=print, lexicon_path: str | None = None,
        duck_db: float | None = None, dialect: str | None = None):
    text = read_script(script_path)     # utf-8-sig: a BOM must not turn line 1 into narration
    script = parse(text, title=os.path.basename(script_path))
    for warning in script.warnings:
        log(f"  ! script {warning}")
    if not any(c.kind == "line" for c in script.cues):
        # a script with no narration still renders: one second of silence, exit code 0, and a
        # file that looks like a finished episode. Say so instead.
        log("  ! the script has no lines to speak — the master will be silence")
    log(f"script: {len([c for c in script.cues if c.kind=='line'])} lines, "
        f"{len([c for c in script.cues if c.kind=='amb'])} beds, "
        f"{len([c for c in script.cues if c.kind=='sfx'])} effects")
    master, timeline = build(script, engine, voices, assets_dir, log=log,
                             lexicon_path=lexicon_path, duck_db=duck_db, dialect=dialect)
    mix.write(out_path, mix.to_stereo(master))
    log(f"wrote {out_path}  {len(master)/render.SR:.1f}s")
    return master, timeline
