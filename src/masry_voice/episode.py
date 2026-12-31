"""Script -> finished episode."""
from __future__ import annotations
import os
import numpy as np
from . import mix, render
from .script import Script, parse
from . import lexicon as lex

PAUSE_S = {"line": 0.35, "scene": 1.2}


def build(script: Script, engine, voices: dict[str, str], assets_dir: str,
          log=print, lexicon_path: str | None = None) -> tuple[np.ndarray, list[dict]]:
    table = lex.load(lexicon_path)
    """Render every line, place beds and effects, return (master, timeline)."""
    timeline, t = [], 0
    speech = np.zeros(0, dtype=np.float32)
    parts: list[np.ndarray] = []
    amb = [(0.0, c.name, c.level) for c in script.cues if c.kind == "amb"]
    for cue in script.cues:
        if cue.kind == "amb":
            continue
        if cue.kind == "sfx":
            timeline.append({"kind": "sfx", "name": cue.name, "at": round(t, 2)})
            continue
        voice = voices.get(cue.speaker, voices.get("narrator", next(iter(voices.values()))))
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
    total = len(speech)

    # beds underneath
    bed_mix = np.zeros(total, dtype=np.float32)
    for at, name, level in amb:
        path = os.path.join(assets_dir, name if name.endswith(".wav") else f"{name}.wav")
        if not os.path.exists(path):
            log(f"  ! missing bed {name} — skipped (run `masry-voice assets`)")
            continue
        b = mix.bed(mix.load_asset(path), total)
        bed_mix += b * float(level)
    if bed_mix.any():
        bed_mix = mix.duck(bed_mix, speech)

    # one-shot effects
    sfx_mix = np.zeros(total, dtype=np.float32)
    for ev in timeline:
        if ev["kind"] != "sfx":
            continue
        path = os.path.join(assets_dir, ev["name"] if ev["name"].endswith(".wav") else f"{ev['name']}.wav")
        if not os.path.exists(path):
            log(f"  ! missing sfx {ev['name']} — skipped")
            continue
        s = mix.load_asset(path)
        start = int(ev["at"] * render.SR)
        end = min(total, start + len(s))
        sfx_mix[start:end] += s[:end - start]

    master = speech + bed_mix + sfx_mix
    master = mix.loudness_normalize(master)
    return master, timeline


def run(script_path: str, out_path: str, engine, voices: dict[str, str],
        assets_dir: str = "assets/audio", log=print, lexicon_path: str | None = None):
    text = open(script_path, encoding="utf-8").read()
    script = parse(text, title=os.path.basename(script_path))
    log(f"script: {len([c for c in script.cues if c.kind=='line'])} lines, "
        f"{len([c for c in script.cues if c.kind=='amb'])} beds, "
        f"{len([c for c in script.cues if c.kind=='sfx'])} effects")
    master, timeline = build(script, engine, voices, assets_dir, log=log,
                             lexicon_path=lexicon_path)
    mix.write(out_path, mix.to_stereo(master))
    log(f"wrote {out_path}  {len(master)/render.SR:.1f}s")
    return master, timeline
