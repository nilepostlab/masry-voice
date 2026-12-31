"""The engine helpers that no test touched: the per-character seed, and the resampler.

Both were mutation survivors on 31 Dec 2026: `voice_seed` could return len(name) and the resampler
could be deleted outright, and 377 tests stayed green.
"""
import numpy as np

from masry_voice import engines
from masry_voice.render import SR


def test_every_character_in_the_cast_gets_its_own_seed():
    # a seed that only saw the name's length gave every five-letter character one random stream
    cast = engines.VoiceTut.FALLBACK_VOICES                 # the cast voicetut-tts actually ships
    seeds = [engines.voice_seed(name) for name in cast]
    assert len(set(seeds)) == len(seeds), "two characters share a seed"
    assert engines.voice_seed("Ahmed") == engines.voice_seed("Ahmed")


def test_resample_keeps_the_signal_and_changes_the_rate():
    one_khz = np.sin(2 * np.pi * 1000 * np.arange(44100) / 44100).astype(np.float32)
    out = engines.resample(one_khz, 44100, SR)
    assert len(out) == SR                                        # one second stays one second
    # a 1 kHz tone has 2000 zero crossings a second at any sample rate
    crossings = int(np.sum(np.diff(np.signbit(out))))
    assert abs(crossings - 2000) < 40, crossings
    assert engines.resample(one_khz, 44100, 44100) is one_khz     # nothing to do, nothing copied


def test_the_pace_becomes_a_rate_and_stays_inside_the_endpoints_window():
    assert engines.edge_rate(1.0) == "+0%"
    assert engines.edge_rate(1.1) == "+10%"
    assert engines.edge_rate(0.9) == "-10%"
    assert engines.edge_rate(1.1, "+20%") == "+30%"       # on top of the engine's own rate
    assert engines.edge_rate(5.0) == "+100%"              # edge-tts stops at +100%
    assert engines.edge_rate(0.1) == "-50%"               # and at -50%


def test_the_edge_engine_hands_the_rate_to_edge_tts(monkeypatch):
    """Edge.speak took a speed and never used it: the CLI passed 1.5, the audio came back at 1.0."""
    import sys
    import types
    import numpy as np
    import soundfile

    seen = {}

    class Communicate:
        def __init__(self, text, voice, rate=None):
            seen["rate"] = rate

        async def stream(self):
            yield {"type": "audio", "data": b"RIFF"}

    monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=Communicate))
    monkeypatch.setattr(soundfile, "read",
                        lambda *a, **k: (np.zeros(engines.SR, dtype=np.float32), engines.SR))
    engines.Edge().speak("أهلاً", "ar-EG-ShakirNeural", speed=1.5)
    assert seen["rate"] == "+50%"


def test_the_voicetut_cast_is_the_librarys_own_list():
    """The property used to return nineteen remembered names: sixteen are not in voicetut-tts at
    all, and "Ali"/"Mohammed" misspell "Aly"/"Mohamed". A stub registry stands in for the loaded
    model, so this needs no package, GPU or checkpoint."""
    class Speaker:
        def __init__(self, name):
            self.speaker_name = name

    class Registry:
        def list_speakers(self):
            return [Speaker("Omar"), Speaker("Hanan")]

    engine = engines.VoiceTut.__new__(engines.VoiceTut)
    engine.tts = Registry()
    assert engine.voices == ["Omar", "Hanan"]

    engine.tts = type("Empty", (), {"list_speakers": lambda self: []})()
    assert engine.voices == engines.VoiceTut.FALLBACK_VOICES     # nothing loaded: the known cast
    assert len(engines.VoiceTut.FALLBACK_VOICES) == 15
    assert "Ahmed" not in engines.VoiceTut.FALLBACK_VOICES


def test_open_engines_are_registered():
    from masry_voice.engines import ENGINES
    assert "kemetone" in ENGINES and "chatterbox" in ENGINES


def test_the_open_engines_refuse_a_pace_they_cannot_keep():
    """`--speed` on an engine that has one pace has to say so, not speak at 1.0."""
    import pytest as _pytest
    from masry_voice.engines_open import Chatterbox, KemeTone
    for cls in (KemeTone, Chatterbox):
        engine = cls.__new__(cls)          # no model, no download: the check runs before that
        with _pytest.raises(SystemExit) as caught:
            engine.speak("سطر", "default", speed=1.1)
        assert "one pace" in str(caught.value)


def test_gemini_is_registered():
    from masry_voice.engines import ENGINES
    assert "gemini" in ENGINES


def test_the_gemini_engine_refuses_a_pace_it_cannot_keep():
    import pytest as _pytest
    from masry_voice.engines_gemini import Gemini
    engine = Gemini.__new__(Gemini)        # no key, no client: the check runs before both
    with _pytest.raises(SystemExit) as caught:
        engine.speak("سطر", "Sadaltager", speed=1.1)
    assert "one pace" in str(caught.value)
