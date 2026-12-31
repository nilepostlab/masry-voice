"""`masry-voice say`: one line of speech with nothing under it."""
import numpy as np
import pytest

from masry_voice import say as saymod
from masry_voice.render import SR

from conftest import StubEngine


def test_say_returns_one_float32_track():
    wave = saymod.say(StubEngine(), "سطر واحد", "stub_male")
    assert wave.ndim == 1
    assert wave.dtype == np.float32
    assert len(wave) > 0


def test_say_speaks_numbers_out_and_applies_the_lexicon():
    eng = StubEngine()
    saymod.say(eng, "مات ١٨ واحد ومش ميت", "stub_male", lexicon={"ميت": "مَيِّت"})
    joined = " ".join(eng.texts)
    assert "تمنتاشر" in joined
    assert "مَيِّت" in joined
    assert not any(ch.isdigit() for ch in joined)


def test_say_has_no_bed_and_no_effect(tmp_path):
    # nothing is loaded from an assets directory, so the output is the voice alone
    eng = StubEngine(amplitude=0.2)
    wave = saymod.say(eng, "سطر", "stub_male")
    assert float(np.abs(wave).max()) <= 0.95


def test_say_limits_a_hot_engine():
    wave = saymod.say(StubEngine(amplitude=2.0), "سطر", "stub_male")
    assert float(np.abs(wave).max()) == pytest.approx(0.95, abs=1e-6)


def test_say_of_nothing_is_empty_not_a_crash():
    assert len(saymod.say(StubEngine(), "؟!", "stub_male")) == 0


def test_write_makes_a_mono_pcm16_24k_file(tmp_path):
    import soundfile as sf
    path = tmp_path / "nested" / "reply.wav"
    saymod.write(str(path), saymod.say(StubEngine(), "سطر", "stub_male"))
    info = sf.info(str(path))
    assert info.samplerate == SR
    assert info.channels == 1
    assert info.subtype == "PCM_16"
    assert info.frames > 0


def test_the_say_module_rate_matches_the_render_rate():
    from masry_voice import render
    assert saymod.SR == render.SR


def test_say_limits_a_nearly_hot_engine():
    """The only hot-engine test used amplitude 2.0, so a limit of 0.999 passed it just as well."""
    wave = saymod.say(StubEngine(amplitude=0.97), "سطر", "stub_male")
    assert float(np.abs(wave).max()) == pytest.approx(0.95, abs=1e-6)
