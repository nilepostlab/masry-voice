"""Speech rendering: numeral cut + 30 ms equal-power crossfade, no silence."""
from __future__ import annotations
import numpy as np

SR = 24000
XFADE_S = 0.030


def join(chunks: list[np.ndarray], xfade: int = int(SR * XFADE_S)) -> np.ndarray:
    out = np.asarray(chunks[0], dtype=np.float32).copy()
    for w in chunks[1:]:
        w = np.asarray(w, dtype=np.float32)
        if xfade and len(out) > xfade and len(w) > xfade:
            ramp = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
            a, b = out[-xfade:], w[:xfade]
            out = np.concatenate([out[:-xfade],
                                  a * np.sqrt(1 - ramp) + b * np.sqrt(ramp),
                                  w[xfade:]])
        else:
            out = np.concatenate([out, w])
    return out


def _speak(engine, text: str, voice: str, speed: float):
    """Call an engine, passing speed only to engines that take one.

    Keeps simple engines (and test stubs) working: speak(text, voice) is still a valid engine.
    """
    import inspect
    params = inspect.signature(engine.speak).parameters
    takes_speed = "speed" in params or any(p.kind == p.VAR_KEYWORD for p in params.values())
    return engine.speak(text, voice, speed=speed) if takes_speed else engine.speak(text, voice)


def render_line(engine, text: str, voice: str, xfade_s: float = XFADE_S,
                lexicon: dict[str, str] | None = None, speed: float = 1.0) -> np.ndarray:
    """One line of script -> waveform.

    Three steps, in this order: numbers written out as words, the pronunciation lexicon
    applied to the spelling, then every numeral cut out and read as its own utterance.
    """
    from .script import split_at_numbers
    from .text import normalize
    from . import lexicon as lex
    pieces = split_at_numbers(text)
    if not pieces:                       # a line of nothing but punctuation
        return np.zeros(0, dtype=np.float32)
    chunks = [_speak(engine, lex.apply(normalize(p), lexicon), voice, speed)
              for p in pieces]
    return join(chunks, int(SR * xfade_s))
