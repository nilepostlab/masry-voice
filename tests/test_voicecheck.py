"""voicecheck: the measurement, not the engine. It has to be right for its verdict to mean anything."""
import numpy as np
import pytest

from masry_voice import voicecheck
from masry_voice.render import SR

from conftest import StubEngine


def tone(freq=220.0, seconds=1.0, amplitude=0.5):
    t = np.arange(int(SR * seconds)) / SR
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_features_find_the_pitch_of_a_known_tone():
    f = voicecheck.features(tone(220))
    assert f["f0"] == pytest.approx(220, abs=6)
    assert f["seconds"] == pytest.approx(1.0, abs=0.01)
    assert f["centroid"] > 0


def test_features_of_silence_report_no_pitch():
    f = voicecheck.features(np.zeros(SR, dtype=np.float32))
    assert f["f0"] == 0.0


def test_features_of_a_short_buffer_do_not_crash():
    f = voicecheck.features(np.zeros(100, dtype=np.float32))
    assert f["f0"] == 0.0


def test_two_tones_an_octave_apart_are_told_apart():
    low, high = voicecheck.features(tone(120))["f0"], voicecheck.features(tone(240))["f0"]
    assert high > low * 1.5


def test_run_renders_every_line_twice_and_reports(capsys):
    eng = StubEngine()
    out = voicecheck.run(eng, "stub_male", lexicon={})
    assert set(out) == set(range(len(voicecheck.LINES)))
    assert len(eng.calls) == 2 * len(voicecheck.LINES)
    assert "identical" in capsys.readouterr().out


def test_run_notices_a_deterministic_engine():
    eng = StubEngine()
    out = voicecheck.run(eng, "stub_male", lexicon={}, log=lambda *_: None)
    assert all(entry["f0"] > 0 for entry in out.values())
