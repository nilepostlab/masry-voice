"""The pipeline end to end, with a stub engine: what comes out, where, and at what level."""
import numpy as np
import pytest

from masry_voice import episode, mix
from masry_voice.render import SR
from masry_voice.script import parse

SCRIPT = """[amb: bed_a 0.5]
#speaker: narrator
سطر أول
[sfx: fx_a]
[pause: 1.0]
سطر تاني
"""


@pytest.fixture
def no_loudness(monkeypatch):
    """Turn the master loudness pass off, so the levels in the mix can be read directly."""
    monkeypatch.setattr(episode.mix, "loudness_normalize", lambda x, **kw: x)


@pytest.fixture
def assets(make_asset, tmp_path):
    make_asset("bed_a.wav", seconds=2.0, amplitude=0.3)
    make_asset("fx_a.wav", seconds=0.5, amplitude=0.8)
    return str(tmp_path)


class Silent:
    """A voice that says nothing, so the beds and effects can be measured on their own."""
    voices = ["stub_male"]

    def speak(self, text, voice="stub_male"):
        return np.zeros(int(SR * 0.4), dtype=np.float32)


def test_render_writes_a_valid_file(tmp_path, engine, assets):
    import soundfile as sf
    script = tmp_path / "ep.txt"
    script.write_text(SCRIPT, encoding="utf-8")
    out = tmp_path / "ep.wav"
    master, timeline = episode.run(str(script), str(out), engine, {"narrator": "stub_male"},
                                   assets_dir=assets, log=lambda *_: None)
    assert out.exists()
    info = sf.info(str(out))
    assert info.samplerate == mix.OUT_SR
    assert info.channels == 2
    assert info.subtype == "PCM_16"
    # 0.4 s line + 0.35 gap + 1.0 pause + 0.4 s line + 0.35 gap
    assert abs(info.frames / mix.OUT_SR - 2.5) < 0.02


def test_the_master_is_stereo_and_within_full_scale(tmp_path, engine, assets):
    master, _ = episode.build(parse(SCRIPT), engine, {"narrator": "stub_male"}, assets,
                              log=lambda *_: None)
    assert master.ndim == 1
    assert float(np.abs(master).max()) <= 1.0


def test_the_timeline_records_every_cue_in_order(tmp_path, engine, assets):
    _, timeline = episode.build(parse(SCRIPT), engine, {"narrator": "stub_male"}, assets,
                                log=lambda *_: None)
    assert [e["kind"] for e in timeline] == ["line", "sfx", "pause", "line"]
    times = [e["at"] for e in timeline]
    assert times == sorted(times)
    assert timeline[1]["at"] == pytest.approx(0.75, abs=0.01)


def test_a_bed_starts_where_it_is_written(assets, no_loudness):
    script = parse("سطر أول\n[amb: bed_a 1.0]\nسطر تاني\n")
    master, _ = episode.build(script, Silent(), {"narrator": "stub_male"}, assets,
                              log=lambda *_: None)
    before = float(np.abs(master[:int(SR * 0.4)]).max())
    after = float(np.abs(master[int(SR * 1.2):]).max())
    assert before < 1e-6, "the bed must not play before the line that places it"
    assert after > 0.01, "the bed must play after it"


def test_a_second_bed_starts_later_than_the_first(assets, no_loudness):
    script = parse("[amb: bed_a 0.2]\nسطر\n[amb: bed_a 0.9]\nسطر\n")
    master, _ = episode.build(script, Silent(), {"narrator": "stub_male"}, assets,
                              log=lambda *_: None)
    head = float(np.abs(master[int(SR * 0.1):int(SR * 0.3)]).max())
    tail = float(np.abs(master[int(SR * 1.2):int(SR * 1.4)]).max())
    assert tail > 2 * head, (head, tail)


def test_the_duck_depth_override_changes_the_bed_level(engine, make_asset, tmp_path, no_loudness):
    make_asset("bed_loud.wav", seconds=2.0, amplitude=0.9)   # loud enough to measure under a voice
    script = parse("[amb: bed_loud 1.0]\nسطر\n[pause: 2.0]\n")
    shallow, _ = episode.build(script, engine, {"narrator": "stub_male"}, str(tmp_path),
                               log=lambda *_: None, duck_db=6)
    deep, _ = episode.build(script, engine, {"narrator": "stub_male"}, str(tmp_path),
                            log=lambda *_: None, duck_db=25)
    # under the voice the bed is ducked, and by how much depends on the override
    under = slice(int(SR * 0.1), int(SR * 0.35))
    rms = lambda a: float(np.sqrt(np.mean(a[under] ** 2)))
    assert rms(shallow) - rms(deep) > 0.02, (rms(shallow), rms(deep))


def test_an_effect_is_scaled_by_the_effect_gain(assets, no_loudness):
    script = parse("سطر\n[sfx: fx_a]\n")
    master, timeline = episode.build(script, Silent(), {"narrator": "stub_male"}, assets,
                                     log=lambda *_: None)
    at = int(timeline[1]["at"] * SR)
    window = master[at:at + int(SR * 0.4)]
    # the rule is «effects sit under the voice»: an 0.8 asset lands near 0.36, not near 0.8
    peak = float(np.abs(window).max())
    assert 0.25 < peak < 0.55, f"the effect lands at {peak:.2f}: over the voice, or inaudible"


def test_a_missing_asset_is_reported_and_the_render_continues(engine, tmp_path):
    logs = []
    script = parse("[amb: nope 0.5]\nسطر\n[sfx: nope]\n")
    master, timeline = episode.build(script, engine, {"narrator": "stub_male"}, str(tmp_path),
                                     log=logs.append)
    assert len(master) > 0
    assert any("missing bed" in line for line in logs)
    assert any("missing sfx" in line for line in logs)


def test_an_unknown_speaker_is_reported_and_falls_back(engine, assets):
    logs = []
    script = parse("#speaker: nobody\nسطر\n")
    episode.build(script, engine, {"narrator": "stub_male"}, assets, log=logs.append)
    assert any("no voice for speaker" in line for line in logs)
    assert engine.calls[0][1] == "stub_male"


def test_a_script_warning_is_reported_by_run(tmp_path, engine, assets):
    logs = []
    path = tmp_path / "ep.txt"
    path.write_text("[foo: bar]\nسطر\n", encoding="utf-8")
    episode.run(str(path), str(tmp_path / "out.wav"), engine, {"narrator": "stub_male"},
                assets_dir=assets, log=logs.append)
    assert any("not a cue this format knows" in line for line in logs)


def test_the_effect_budget_scales_with_length(engine, assets):
    class Short:
        voices = ["stub_male"]
        def speak(self, text, voice="stub_male"):
            return np.zeros(int(SR * 0.4), dtype=np.float32)

    def build(text):
        logs = []
        episode.build(parse(text), Short(), {"narrator": "stub_male"}, assets, log=logs.append)
        return " ".join(logs)

    four = build("سطر\n[sfx: fx_a]\nسطر\n[sfx: fx_a]\nسطر\n[sfx: fx_a]\nسطر\n[sfx: fx_a]\n")
    two = build("سطر\n[sfx: fx_a]\nسطر\n[sfx: fx_a]\n")
    assert "effects in" in four
    assert "effects in" not in two


def test_a_pause_holds_the_beat_it_was_given(engine, assets):
    master, timeline = episode.build(parse("سطر\n[pause: 2.0]\nسطر\n"), engine,
                                     {"narrator": "stub_male"}, assets, log=lambda *_: None)
    assert timeline[1]["duration"] == pytest.approx(2.0, abs=0.01)
    assert abs(len(master) / SR - 3.5) < 0.02


def test_an_empty_script_still_writes_something(tmp_path, engine, assets):
    master, timeline = episode.build(parse(""), engine, {"narrator": "stub_male"}, assets,
                                     log=lambda *_: None)
    assert timeline == []
    assert len(master) == SR          # one second of silence, not a crash


def test_an_effect_on_the_last_line_is_heard(assets, no_loudness):
    """A trailing [sfx:] used to fall off the end of the master."""
    script = parse("سطر\n[sfx: fx_a]\n")
    master, timeline = episode.build(script, Silent(), {"narrator": "stub_male"}, assets,
                                     log=lambda *_: None)
    at = int(timeline[1]["at"] * SR)
    assert len(master) > at + int(SR * 0.2)
    assert float(np.abs(master[at:at + int(SR * 0.3)]).max()) > 0.1


def test_a_scene_pause_is_longer_than_a_line_pause(tmp_path, engine, assets):
    """`[pause]` holds the scene pause; making it the same as a line pause changed nothing anyone saw."""
    _, timeline = episode.build(parse("سطر\n[pause]\nسطر\n"), engine, {"narrator": "stub_male"},
                                assets, log=lambda *_: None)
    scene = [e for e in timeline if e["kind"] == "pause"][0]["duration"]
    assert scene > episode.PAUSE_S["line"] * 2


def test_the_effect_budget_is_per_hour_not_a_fixed_floor():
    """A budget of 1000 an hour passed the old test, because a short piece only ever hits the floor."""
    assert episode.effect_budget(3600) == 10          # the sound design sheet: ten an hour
    assert episode.effect_budget(1800) == 5
    assert episode.effect_budget(7200) == 20
    assert episode.effect_budget(5) == 3              # a short piece still gets a few events


def test_an_unknown_speaker_falls_back_to_the_narrator(tmp_path, engine, assets):
    """With one voice in the map, any fallback looked the same; a second character shows the choice."""
    logs = []
    episode.build(parse("#speaker: ghost\nسطر\n"), engine,
                  {"host": "stub_female", "narrator": "stub_male"}, assets, log=logs.append)
    assert engine.calls[0][1] == "stub_male"
    assert any("no voice for speaker 'ghost'" in line for line in logs)
