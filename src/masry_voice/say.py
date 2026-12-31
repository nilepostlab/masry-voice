"""One line of speech, nothing under it.

    masry-voice say --text "..." -o reply.wav [--speed 1.05]

For a voice reply, not an episode: no bed, no effects, no pause padding, the character's locked
seed, numbers spoken out and the pronunciation lexicon applied. Mono at the model's own 24 kHz,
so nothing is resampled on the way out.
"""
from __future__ import annotations
import numpy as np

SR = 24000


def say(engine, text: str, voice: str = "arzcs_male", lexicon: dict | None = None,
        speed: float = 1.0) -> np.ndarray:
    from .render import render_line
    wave = render_line(engine, text, voice, lexicon=lexicon, speed=speed)
    peak = float(np.abs(wave).max()) if wave.size else 0.0
    if peak > 0.95:
        wave = wave * (0.95 / peak)
    return wave.astype(np.float32)


def write(path: str, wave: np.ndarray):
    import os, soundfile as sf
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    sf.write(path, wave, SR, subtype="PCM_16")
