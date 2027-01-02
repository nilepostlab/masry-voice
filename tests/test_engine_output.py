"""An engine that returns nothing, NaN or garbage has to stop the render, not leave a silent hole.

Before this, `render_line` joined whatever came back: an empty array became a 0-sample utterance, a
`None` became a NaN sample, and the NaN survived the loudness pass and the stereo pass and was
written as silence in the PCM16 file — an episode with a hole in it, exit code 0, no error. The
hot-engine case is different and stays as it was: `say` limits a 2.0 peak to 0.95 and the master's
loudness pass limits to -1.5 dBFS, so a plausible-but-loud engine is not refused.
"""
import numpy as np
import pytest

from masry_voice import episode, say as saymod
from masry_voice.render import BadWaveform, SR, check_waveform, render_line
from masry_voice.script import parse

from conftest import StubEngine


class Silent:
    """An engine that comes back with an empty array: a model that declined to say the line."""

    voices = ["stub_male"]

    def __init__(self):
        self.calls = []

    def speak(self, text, voice="stub_male"):
        self.calls.append(text)
        return np.zeros(0, dtype=np.float32)


class Nothing:
    voices = ["stub_male"]

    def speak(self, text, voice="stub_male"):
        return None


class NotFinite:
    voices = ["stub_male"]

    def __init__(self, value=float("nan")):
        self.value = value

    def speak(self, text, voice="stub_male"):
        return np.full(int(SR * 0.1), self.value, dtype=np.float32)


class Absurd:
    voices = ["stub_male"]

    def speak(self, text, voice="stub_male"):
        return np.full(int(SR * 0.1), 1e6, dtype=np.float32)


def test_an_empty_answer_for_a_real_line_is_an_error():
    with pytest.raises(BadWaveform) as exc:
        render_line(Silent(), "في أول الليل", "stub_male")
    assert "no audio" in str(exc.value)
    assert "في أول الليل" in str(exc.value)
    assert "Silent" in str(exc.value)


def test_none_is_an_error_not_a_nan_sample():
    with pytest.raises(BadWaveform) as exc:
        render_line(Nothing(), "سطر", "stub_male")
    assert "None" in str(exc.value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_sample_is_an_error(value):
    with pytest.raises(BadWaveform) as exc:
        render_line(NotFinite(value), "سطر", "stub_male")
    assert "non-finite" in str(exc.value)


def test_a_peak_far_past_full_scale_is_an_error():
    with pytest.raises(BadWaveform) as exc:
        render_line(Absurd(), "سطر", "stub_male")
    assert "not audio" in str(exc.value)


def test_a_hot_engine_is_still_limited_not_refused():
    """The documented behaviour: a 2.0 peak is limited by say(), not treated as a broken engine."""
    wave = saymod.say(StubEngine(amplitude=2.0), "سطر", "stub_male")
    assert float(np.abs(wave).max()) == pytest.approx(0.95, abs=1e-6)
    assert np.isfinite(wave).all()


def test_a_line_with_nothing_to_pronounce_never_reaches_the_engine():
    eng = Silent()
    out = render_line(eng, "؟!", "stub_male")
    assert len(out) == 0
    assert eng.calls == []


def test_check_waveform_flattens_a_stereo_answer():
    w = check_waveform(np.zeros((2, 100), dtype=np.float32), StubEngine(), "سطر")
    assert w.ndim == 1 and w.size == 200


def test_the_episode_stops_instead_of_writing_a_silent_master(tmp_path):
    with pytest.raises(BadWaveform):
        episode.build(parse("سطر أول\nسطر تاني\n"), Silent(), {"narrator": "stub_male"},
                      str(tmp_path), log=lambda *_: None)


def test_a_non_finite_master_is_refused_before_it_is_written(tmp_path, monkeypatch):
    """The second line of defence: even if a line got past render_line, the master is checked."""
    monkeypatch.setattr(episode.render, "render_line",
                        lambda *a, **kw: np.full(int(SR * 0.2), np.nan, dtype=np.float32))
    with pytest.raises(BadWaveform) as exc:
        episode.build(parse("سطر\n"), StubEngine(), {"narrator": "stub_male"}, str(tmp_path),
                      log=lambda *_: None)
    assert "master" in str(exc.value)
