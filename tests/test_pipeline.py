import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from masry_voice.render import join
from masry_voice.script import parse
from masry_voice import mix

def test_join_is_sample_accurate():
    a = np.ones(24000, dtype=np.float32) * 0.5
    b = np.ones(24000, dtype=np.float32) * 0.5
    out = join([a, b])
    assert abs(len(out) - (48000 - int(24000 * 0.030))) < 2
    # equal-power crossfade of correlated material can rise to ~0.707 of the source
    assert float(np.abs(out).max()) <= 0.72

def test_script_parses_directives():
    s = parse("#speaker: host\n[amb: bed_market 0.2]\nأهلاً\n[sfx: fx_match]\nماشي")
    kinds = [c.kind for c in s.cues]
    assert kinds == ["amb", "line", "sfx", "line"]
    assert s.cues[1].speaker == "host"

def test_duck_lowers_bed_under_speech():
    bed = np.ones(24000 * 4, dtype=np.float32) * 0.3
    speech = np.zeros_like(bed)
    speech[24000:24000 * 3] = 0.5
    out = mix.duck(bed, speech)
    assert out[24000 * 2] < out[0]

def test_duck_depth_is_the_config_value():
    bed = np.ones(24000 * 4, dtype=np.float32) * 0.5
    speech = np.zeros_like(bed)
    speech[24000:24000 * 3] = 0.5
    out = mix.duck(bed, speech, depth_db=mix.DUCK_DB)
    quiet = float(np.median(np.abs(out[24000 * 2 - 2000:24000 * 2])))
    loud = float(np.median(np.abs(out[500:2000])))
    drop = 20 * np.log10(loud / max(quiet, 1e-9))
    assert mix.DUCK_DB - 4 <= drop <= mix.DUCK_DB + 6, f"bed dropped {drop:.1f} dB, expected about {mix.DUCK_DB}"

def test_hash_lines_are_comments():
    s = parse("#\n# a comment\n#speaker: host\nمرحبا")
    assert [c.kind for c in s.cues] == ["line"]
    assert s.cues[0].speaker == "host"


def test_bed_starts_where_it_is_written(tmp_path):
    """An [amb:] line starts the bed where it appears, not at 0:00."""
    import soundfile as sf
    from masry_voice import episode

    class Stub:
        voices = ["v"]
        def speak(self, text, voice="v"):
            return np.zeros(int(24000 * 0.4), dtype=np.float32)

    sf.write(tmp_path / "bed_x.wav", np.full(24000, 0.3, dtype=np.float32), 24000)
    script = parse("سطر أول\n[amb: bed_x 1.0]\nسطر تاني\n")
    master, _ = episode.build(script, Stub(), {"narrator": "v"}, str(tmp_path), log=lambda *_: None)
    before = float(np.abs(master[:int(24000 * 0.4)]).max())
    after = float(np.abs(master[int(24000 * 1.2):]).max())
    assert before == 0.0, "the bed must not be playing before the line that places it"
    assert after > 0.01, "the bed must be playing after it"


def test_bed_loops_without_a_click():
    """A bed shorter than the episode is crossfaded at the loop point, not butted."""
    n = 6100                                   # 53.375 periods of 210 Hz: the splice lands mid-cycle
    t = np.arange(n) / 24000
    sine = (0.5 * np.sin(2 * np.pi * 210 * t)).astype(np.float32)
    out = mix.bed(sine, 24000 * 3)
    assert len(out) == 24000 * 3
    assert float(np.abs(np.diff(out)).max()) < 0.05, "the loop point steps"


def test_pause_cue_holds_a_beat():
    s = parse("أول\n[pause: 1.0]\nتاني\n")
    assert [c.kind for c in s.cues] == ["line", "pause", "line"]
    assert s.cues[1].seconds == 1.0
    assert parse("[pause]\n").cues[0].seconds == 0.0      # the scene pause


def test_pause_cue_adds_silence(tmp_path):
    from masry_voice import episode

    class Stub:
        voices = ["v"]
        def speak(self, text, voice="v"):
            return np.zeros(int(24000 * 0.4), dtype=np.float32)

    master, timeline = episode.build(parse("أول\n[pause: 1.0]\nتاني\n"), Stub(),
                                     {"narrator": "v"}, str(tmp_path), log=lambda *_: None)
    # 0.4 s line + 0.35 s gap + 1.0 s pause + 0.4 s line + 0.35 s gap
    assert abs(len(master) / 24000 - 2.5) < 0.02
    assert [e["kind"] for e in timeline] == ["line", "pause", "line"]


def test_effect_budget_scales_with_length(tmp_path):
    from masry_voice import episode

    class Stub:
        voices = ["v"]
        def speak(self, text, voice="v"):
            return np.zeros(int(24000 * 0.4), dtype=np.float32)

    def build(text):
        logs = []
        episode.build(parse(text), Stub(), {"narrator": "v"}, str(tmp_path), log=logs.append)
        return " ".join(logs)

    four = build("سطر\n[sfx: a]\nسطر\n[sfx: b]\nسطر\n[sfx: c]\nسطر\n[sfx: d]\n")
    two = build("سطر\n[sfx: a]\nسطر\n[sfx: b]\n")
    assert "effects in" in four, "four effects in three seconds should warn"
    assert "effects in" not in two, "two effects in a short piece are within the budget"
