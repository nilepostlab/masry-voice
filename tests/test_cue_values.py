"""A cue value that is not a number, and a level that never reached the mix.

Two failures, both silent in their own way. `[pause: 1.2.3]` matched the value pattern, float() raised
ValueError from inside parse(), and a typo in a cue line ended the render with a traceback instead of
the warning this format promises. And `[sfx: name 0.2]` was parsed, validated and warned about, then
dropped: episode.build multiplied every effect by mix.SFX_GAIN alone, so 0.05 and 0.9 rendered
identical audio and a sound-design decision written in the script did nothing.

The default level is the reference for mix.SFX_GAIN, so a bare `[sfx: name]` mixes exactly as loudly
as it did before the level was read.
"""
import numpy as np
import pytest

from masry_voice import episode, mix
from masry_voice.render import SR
from masry_voice.script import parse

from conftest import StubEngine


class Silent:
    """A voice that says nothing, so the effect can be measured on its own."""
    voices = ["stub_male"]

    def speak(self, text, voice="stub_male"):
        return np.zeros(int(SR * 0.4), dtype=np.float32)


@pytest.fixture
def no_loudness(monkeypatch):
    monkeypatch.setattr(episode.mix, "loudness_normalize", lambda x, **kw: x)


@pytest.fixture
def fx_asset(make_asset, tmp_path):
    make_asset("fx_a.wav", seconds=0.5, amplitude=0.8)
    return str(tmp_path)


def peak_of(script, assets):
    master, _ = episode.build(parse(script), Silent(), {"narrator": "stub_male"}, assets,
                              log=lambda *_: None)
    return float(np.abs(master).max())


@pytest.mark.parametrize("line", ["[pause: 1.2.3]", "[pause: ..]", "[pause: 1..5]"])
def test_a_pause_value_that_is_not_a_number_is_reported_not_raised(line):
    s = parse(line + "\nسطر\n")
    assert [c.kind for c in s.cues] == ["line"]
    assert any("not a number" in w for w in s.warnings), s.warnings


@pytest.mark.parametrize("line", ["[amb: bed_a 1.2.3]", "[sfx: fx_a ..]"])
def test_a_level_that_is_not_a_number_is_reported_not_raised(line):
    s = parse(line + "\nسطر\n")
    assert [c.kind for c in s.cues] == ["line"]
    assert any("not a number" in w for w in s.warnings), s.warnings


def test_a_bad_cue_does_not_stop_the_render(tmp_path, engine):
    """The whole point: one bad line, one warning, the episode still renders."""
    assets = tmp_path / "assets"
    assets.mkdir()
    script = tmp_path / "ep.txt"
    script.write_text("[pause: 1.2.3]\nسطر أول\n[sfx: fx_a 1.2.3]\nسطر تاني\n", encoding="utf-8")
    out = tmp_path / "ep.wav"
    _, timeline = episode.run(str(script), str(out), engine, {"narrator": "stub_male"},
                              assets_dir=str(assets), log=lambda *_: None)
    assert out.exists()
    assert [e["kind"] for e in timeline] == ["line", "line"]


def test_the_effect_level_reaches_the_mix(no_loudness, fx_asset):
    quiet = peak_of("سطر\n[sfx: fx_a 0.1]\n", fx_asset)
    loud = peak_of("سطر\n[sfx: fx_a 0.9]\n", fx_asset)
    assert quiet < loud
    assert quiet == pytest.approx(loud * (0.1 / 0.9), rel=0.02)


def test_a_bare_effect_keeps_the_gain_it_had(no_loudness, fx_asset):
    """0.8 amplitude asset at the default level is exactly mix.SFX_GAIN x the asset, as before."""
    assert peak_of("سطر\n[sfx: fx_a]\n", fx_asset) == pytest.approx(0.8 * mix.SFX_GAIN, abs=1e-3)


def test_sfx_gain_is_the_gain_at_the_default_level_and_scales_around_it():
    gain = mix.sfx_gain                     # added with this fix: the missing name is the failure
    default = getattr(mix, "SFX_LEVEL_REF", 0.7)
    assert gain() == pytest.approx(mix.SFX_GAIN)
    assert gain(default) == pytest.approx(mix.SFX_GAIN)
    assert gain(1.0) > gain(0.5) > gain(0.0) == 0.0


def test_the_timeline_carries_the_level_it_used(tmp_path, engine, fx_asset):
    _, timeline = episode.build(parse("سطر\n[sfx: fx_a 0.25]\n"), engine, {"narrator": "stub_male"},
                                fx_asset, log=lambda *_: None)
    assert timeline[1]["level"] == 0.25
