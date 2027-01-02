"""English inside an Egyptian sentence.

Every engine here is an Arabic engine. Handed Latin letters the tiny-voca front end either spells
the word out or asks for an English phonemiser, and before this layer existed the first English
word in a line ended the render with a FileNotFoundError. The English layer spells the word the
way an Arabic front end has to read it, so the sentence keeps going.
"""
import os

from masry_voice import lexicon
from masry_voice.render import render_line

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LATIN = lambda text: [c for c in text if c.isascii() and c.isalpha()]  # noqa: E731


def test_an_english_word_gets_an_arabic_spelling():
    table = lexicon.load()
    assert lexicon.apply("test", table) == "تِست"


def test_the_case_a_script_writes_does_not_matter():
    table = lexicon.load()
    for written in ("test", "Test", "TEST", "tEsT"):
        assert lexicon.apply(written, table) == "تِست", written


def test_an_english_word_is_not_found_inside_a_longer_one():
    """A Latin boundary of its own: without it «test» is replaced inside «testxyz»."""
    table = lexicon.load()
    assert lexicon.apply("testxyz", table) == "testxyz"
    assert lexicon.apply("test", table) == "تِست"


def test_a_mixed_line_keeps_the_arabic_and_replaces_the_english():
    table = lexicon.load()
    out = lexicon.apply("الحلقة على podcast و test في meeting", table)
    assert "podcast" not in out and "test" not in out and "meeting" not in out
    assert "الحَلْقَة" in out          # the Arabic layer still did its work
    assert not LATIN(out)


def test_a_word_that_is_not_in_the_layer_is_left_alone():
    """No crash and no invention: it reaches the engine as it was written."""
    table = lexicon.load()
    assert lexicon.apply("zzqqxx", table) == "zzqqxx"


def test_a_word_written_with_both_scripts_does_not_crash():
    table = lexicon.load()
    out = lexicon.apply("testحاجة", table)
    assert out.count("تِست") == 1


def test_a_sentence_with_a_number_and_an_english_word(engine):
    """The number is spoken out, the English word is respelled, and nothing Latin or numeric is
    left for the engine to guess at."""
    table = lexicon.load()
    render_line(engine, "سنة ١٩٣١ test في meeting", "stub_male", lexicon=table)
    said = " ".join(engine.texts)
    # the number is spoken out (the dictionary then marks those words, which is the point of it)
    assert "أَلْف" in said and "وتلاتين" in said
    assert "تِست" in said
    assert not LATIN(said), said
    assert not any(ch.isdigit() for ch in said), said


def test_a_whole_mixed_sentence_reaches_the_engine_clean(engine):
    table = lexicon.load()
    line = ("الحكاية دي على podcast، والـ test كان في meeting مع Higgs سنة ١٩٣١.")
    render_line(engine, line, "stub_male", lexicon=table)
    said = " ".join(engine.texts)
    assert not LATIN(said), said
    assert "هِگز" in said
    assert "١٩٣١" not in said


def test_the_example_script_speaks_end_to_end(engine):
    """`say --text-file examples/ep01_after_midnight.txt` used to die on its first cue line."""
    from masry_voice.cli import narrated_text
    raw = open(os.path.join(ROOT, "examples", "ep01_after_midnight.txt"), encoding="utf-8").read()
    text = narrated_text(raw, "examples/ep01_after_midnight.txt")
    table = lexicon.load()
    render_line(engine, text, "stub_male", lexicon=table)
    said = " ".join(engine.texts)
    assert len(said.split()) > 20
    assert not LATIN(said), said


def test_the_layer_is_only_read_for_latin_text():
    """The Arabic pass does not build the 125,923-key matcher: a render with no English in it
    pays nothing for the layer being there."""
    table = lexicon.load()
    lexicon.apply("كلام عربي فقط", table)          # builds the Arabic matcher
    latin = lexicon._split(table)[1]
    assert not getattr(latin, "_re", None), "the Latin matcher was built for an Arabic-only line"
