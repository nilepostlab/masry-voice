"""The numeral cut: every number is read as its own utterance, and nothing else is."""
import numpy as np
import pytest

from masry_voice.render import SR, join, render_line
from masry_voice.script import split_at_numbers

from conftest import StubEngine


def texts_for(line, lexicon=None):
    eng = StubEngine()
    render_line(eng, line, "stub_male", lexicon=lexicon)
    return eng.texts


def test_a_numeral_anywhere_is_its_own_utterance():
    assert split_at_numbers("الحكاية بدأت سنة ١٩٣١ في القرية.") == [
        "الحكاية بدأت سنة ", "١٩٣١", " في القرية."]


def test_a_numeral_at_the_very_start():
    assert split_at_numbers("١٩٣١ كانت سنة صعبة") == ["١٩٣١", " كانت سنة صعبة"]


def test_a_numeral_at_the_very_end():
    assert split_at_numbers("مات ١٨") == ["مات ", "١٨"]


def test_repeated_numerals_are_each_cut():
    assert split_at_numbers("١٨ و١٨ و١٨") == ["١٨", "و١٨", "و١٨"]


def test_two_numerals_side_by_side():
    assert split_at_numbers("١٨٨٨ ١٨٨٨") == ["١٨٨٨", "١٨٨٨"]


def test_punctuation_only_pieces_are_dropped():
    pieces = split_at_numbers("سنة ١٩٣١.")
    assert pieces == ["سنة ", "١٩٣١"]
    assert all(p.strip() for p in pieces)


def test_a_percent_sign_travels_with_its_number():
    assert "٥٠٪" in split_at_numbers("الناس ٥٠٪ مش مصدقين")
    assert "في المية" in " ".join(texts_for("الناس ٥٠٪ مش مصدقين"))


def test_a_minus_sign_travels_with_its_number():
    assert split_at_numbers("من -٥ جنيه") == ["من ", "-٥", " جنيه"]
    assert "سالب خمسة" in texts_for("من -٥ جنيه")


@pytest.mark.parametrize("line,expected", [
    ("و١٨ واحد", ["و١٨", " واحد"]),
    ("بـ٣ جنيه", ["بـ٣", " جنيه"]),
    ("والـ٣ جنيهات", ["والـ٣", " جنيهات"]),
    ("للـ٤", ["للـ٤"]),
    ("بالـ٢٠٢٦", ["بالـ٢٠٢٦"]),
])
def test_a_proclitic_stays_on_its_number(line, expected):
    assert split_at_numbers(line) == expected


def test_a_real_word_before_a_numeral_is_not_swallowed():
    # «سنة» is a word, not a proclitic: it stays its own utterance.
    assert split_at_numbers("سنة١٩٣١") == ["سنة", "١٩٣١"]


def test_no_piece_is_empty_or_punctuation_only():
    for line in ["١٨، ١٩", "(١٨)", "«١٨»", "١٩٣١.", "١٨! ١٩؟"]:
        for piece in split_at_numbers(line):
            assert piece.strip()
            assert any(ch.isalnum() or "\u0600" <= ch <= "\u06FF" for ch in piece), (line, piece)


def test_what_the_engine_is_asked_to_say_has_no_digits():
    for line in ["مات ١٨ واحد", "سنة ١٩٣١", "٥٠٪ من الناس", "من -٥ جنيه", "و١٨ واحد"]:
        for text in texts_for(line):
            assert not any(ch.isdigit() for ch in text), (line, text)


def test_each_numeral_is_said_once():
    eng = StubEngine()
    render_line(eng, "طفينا ١٨ قنديل في سنة ١٩٣١", "stub_male")
    joined = " ".join(eng.texts)
    assert joined.count("تمنتاشر") == 1
    assert joined.count("ألف وتسعمية وواحد وتلاتين") == 1


def test_the_lexicon_runs_before_synthesis():
    texts = texts_for("اللي في الضلمة مش ميت", lexicon={"ميت": "مَيِّت"})
    assert any("مَيِّت" in t for t in texts), texts


def test_an_empty_line_renders_nothing_but_does_not_crash():
    eng = StubEngine()
    out = render_line(eng, "", "stub_male")
    assert out.dtype == np.float32


def test_join_is_sample_accurate_and_bounded():
    a = np.ones(SR, dtype=np.float32) * 0.5
    b = np.ones(SR, dtype=np.float32) * 0.5
    out = join([a, b])
    assert abs(len(out) - (2 * SR - int(SR * 0.030))) < 2
    assert float(np.abs(out).max()) <= 0.72


def test_join_of_one_chunk_is_that_chunk():
    a = np.arange(100, dtype=np.float32)
    assert np.array_equal(join([a]), a)


def test_join_of_a_chunk_shorter_than_the_crossfade_does_not_crash():
    a = np.ones(10, dtype=np.float32)
    out = join([a, a])
    assert len(out) == 20


def test_the_crossfade_holds_the_energy_of_two_unrelated_signals():
    """Equal power, not a linear fade: a linear one dips the seam of two uncorrelated signals.

    Nothing tested this, so replacing the square roots with a straight ramp kept the whole suite
    green while putting a 22% dip at every numeral join.
    """
    rng = np.random.default_rng(3)
    a = (rng.standard_normal(SR // 2) * 0.1).astype(np.float32)
    b = (rng.standard_normal(SR // 2) * 0.1).astype(np.float32)
    out = join([a, b])
    seam = out[len(a) - int(SR * 0.030):len(a)]

    def rms(v):
        return float(np.sqrt(np.mean(v.astype(np.float64) ** 2)))

    ratio = rms(seam) / rms(a)
    assert 0.90 < ratio < 1.10, f"the seam is at {ratio:.2f} of the level either side of it"
