"""One test per bug found in the review of 31 Dec 2026, so none of them can come back.

Each test names the symptom as it was seen, not the fix.
"""
import io
import sys
import time
import types

import numpy as np
import pytest

from masry_voice import engines, episode, mix
from masry_voice.render import SR, render_line
from masry_voice.script import parse, split_at_numbers
from masry_voice.text import cardinal, normalize

from conftest import StubEngine


def test_fifty_thousand_is_not_fifty_thousands():
    assert cardinal(50000) == "خمسين ألف"          # was «خمسين آلاف»


def test_a_year_with_a_marker_is_not_a_job_title():
    assert normalize("سنة ١٩٩٠ م.") == "سنة ألف وتسعمية وتسعين ميلادي"   # was «… المهندس»
    assert normalize("سنة ١٩٩٠م") == "سنة ألف وتسعمية وتسعين ميلادي"     # the dotless form too
    assert normalize("م. أحمد") == "المهندس أحمد"                        # the title still works


def test_a_number_glued_to_a_letter_is_still_spoken_out():
    assert normalize("و١٨") == "وتمنتاشر"          # was «و18»: \b never fired there
    assert not any(ch.isdigit() for ch in normalize("و١٨"))


def test_a_ten_digit_number_is_spoken_out():
    assert not any(ch.isdigit() for ch in normalize("١٢٣٤٥٦٧٨٩٠"))


def test_a_percent_sign_survives_the_numeral_cut():
    eng = StubEngine()
    render_line(eng, "الناس ٥٠٪ مش مصدقين", "stub_male")
    assert any("في المية" in text for text in eng.texts)   # was lost between the cut and the rule


def test_a_proclitic_does_not_become_a_one_letter_utterance():
    assert split_at_numbers("و١٨ واحد") == ["و١٨", " واحد"]      # was ["و", "١٨", " واحد"]


def test_a_bed_starts_where_the_script_puts_it():
    class Silent:
        voices = ["v"]
        def speak(self, text, voice="v"):
            return np.zeros(int(SR * 0.4), dtype=np.float32)

    import soundfile as sf
    import tempfile, pathlib
    tmp = pathlib.Path(tempfile.mkdtemp())
    sf.write(tmp / "bed.wav", np.full(SR, 0.3, dtype=np.float32), SR)
    master, _ = episode.build(parse("سطر\n[amb: bed 1.0]\nسطر\n"), Silent(), {"narrator": "v"},
                              str(tmp), log=lambda *_: None)
    assert float(np.abs(master[:int(SR * 0.4)]).max()) < 1e-6   # was 0.139: every bed started at 0:00


def test_a_bed_loops_without_a_click():
    n = 6100
    t = np.arange(n) / SR
    sine = (0.5 * np.sin(2 * np.pi * 210 * t)).astype(np.float32)
    assert float(np.abs(np.diff(mix.bed(sine, SR * 3))).max()) < 0.05


def test_sentences_inside_one_line_are_crossfaded(monkeypatch):
    class Model:
        pass

    class Tvn:
        @staticmethod
        def speak(model, text, voice, seed=0):
            return np.full(1000, 0.5, dtype=np.float32)

    eng = engines.TinyVoca.__new__(engines.TinyVoca)
    eng.model, eng._tvn = Model(), Tvn
    out = eng.speak("جملة أولى. جملة تانية.", "arzcs_male")
    assert len(out) == 2000 - int(SR * 0.030)     # was a hard butt joint at 2000


def test_the_edge_engine_retries_once(monkeypatch):
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.zeros(1000, dtype=np.float32), SR, format="WAV")
    wav = buf.getvalue()

    calls = {"n": 0}
    def fake_go_sync(coro):
        coro.close()
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("the service closed the connection")
        return io.BytesIO(wav)

    monkeypatch.setattr(engines, "go_sync", fake_go_sync)
    monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=lambda *a, **k: object()))
    monkeypatch.setattr(time, "sleep", lambda s: None)

    audio = engines.Edge().speak("سطر", "ar-EG-ShakirNeural")
    assert calls["n"] == 2
    assert len(audio) == 1000


def test_the_edge_engine_gives_up_after_two_attempts(monkeypatch):
    calls = {"n": 0}
    def fake_go_sync(coro):
        coro.close()
        calls["n"] += 1
        raise ConnectionError("still down")

    monkeypatch.setattr(engines, "go_sync", fake_go_sync)
    monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=lambda *a, **k: object()))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    with pytest.raises(ConnectionError):
        engines.Edge().speak("سطر", "ar-EG-ShakirNeural")
    assert calls["n"] == 2


def test_the_scene_pause_is_reachable():
    assert parse("[pause]").cues[0].seconds is None      # was dead config nothing could reach
    assert parse("[pause: 0.5]").cues[0].seconds == 0.5


def test_the_effect_budget_is_per_hour_not_per_file():
    class Short:
        voices = ["v"]
        def speak(self, text, voice="v"):
            return np.zeros(int(SR * 0.4), dtype=np.float32)

    logs = []
    import tempfile, pathlib
    tmp = str(pathlib.Path(tempfile.mkdtemp()))
    episode.build(parse("سطر\n[sfx: a]\nسطر\n[sfx: b]\n"), Short(), {"narrator": "v"}, tmp,
                  log=logs.append)
    assert not any("effects in" in line for line in logs)


def test_an_empty_line_renders_silence_instead_of_raising():
    out = render_line(StubEngine(), "؟!", "stub_male")
    assert len(out) == 0          # was IndexError in join()


def test_an_effect_on_the_last_line_is_heard():
    class Silent:
        voices = ["v"]
        def speak(self, text, voice="v"):
            return np.zeros(int(SR * 0.4), dtype=np.float32)

    import soundfile as sf
    import tempfile, pathlib
    tmp = pathlib.Path(tempfile.mkdtemp())
    sf.write(tmp / "fx.wav", np.full(int(SR * 0.5), 0.8, dtype=np.float32), SR)
    master, timeline = episode.build(parse("سطر\n[sfx: fx]\n"), Silent(), {"narrator": "v"},
                                     str(tmp), log=lambda *_: None)
    at = int(timeline[1]["at"] * SR)
    assert len(master) > at and float(np.abs(master[at:]).max()) > 0.1   # was dropped


def test_a_range_is_not_a_date():
    assert normalize("٣-٥ أيام") == "تلاتة إلى خمسة أيام"      # was «التالت من الخامس»


def test_a_decimal_percentage_keeps_its_fraction():
    assert normalize("٣.٥٪") == "تلاتة فاصلة خمسة في المية"     # was «تلاتة في المية»


def test_a_negative_number_is_spoken_as_negative():
    assert normalize("-٥") == "سالب خمسة"                        # was «-خمسة»


def test_a_malformed_cue_is_reported_and_not_read_aloud():
    s = parse("[foo: bar]\nسطر\n")
    assert [c.kind for c in s.cues] == ["line"]                  # was read aloud as text
    assert s.warnings


def test_a_year_marker_does_not_eat_the_word_after_it():
    # «سنة ١٩٣١ مش سهلة» came out «… وتلاتين ميلاديش سهلة», and «٢٠٢٤ موسم» came out
    # «… ميلاديوسم»: the AD rule let a bare «م» match and then took the first letter of the next
    # word. A marker is a «م» that no Arabic letter follows.
    assert normalize("سنة ١٩٣١ مش سهلة") == "سنة ألف وتسعمية وواحد وتلاتين مش سهلة"
    assert normalize("في ٢٠٢٤ موسم") == "في ألفين وأربعة وعشرين موسم"
    assert normalize("١٩٩٠ مصر") == "ألف وتسعمية وتسعين مصر"
    # and the marker itself still reads as one
    assert normalize("سنة ١٩٩٠ م.") == "سنة ألف وتسعمية وتسعين ميلادي"
    assert normalize("سنة ١٩٩٠م") == "سنة ألف وتسعمية وتسعين ميلادي"
