"""The script format: every directive it claims, and what it does with what it cannot parse.

The rule the tests hold the parser to: a line that is not a cue the format knows is reported
in Script.warnings and skipped, never read aloud. A line that is text stays text.
"""
import pytest

from masry_voice.script import MAX_PAUSE_S, Cue, parse


def kinds(script):
    return [c.kind for c in script.cues]


def test_a_plain_script_is_all_lines():
    s = parse("سطر أول\nسطر تاني\n")
    assert kinds(s) == ["line", "line"]
    assert [c.text for c in s.cues] == ["سطر أول", "سطر تاني"]
    assert not s.warnings


def test_speaker_directive_applies_to_the_lines_below():
    s = parse("#speaker: host\nأهلاً\n#speaker: elder\nماشي\n")
    assert [(c.speaker, c.text) for c in s.cues] == [("host", "أهلاً"), ("elder", "ماشي")]


def test_a_bed_carries_its_level_or_defaults():
    s = parse("[amb: bed_market 0.2]\nسطر\n")
    assert s.cues[0] == Cue("amb", name="bed_market", level=0.2)
    s = parse("[amb: bed_market]\nسطر\n")
    assert s.cues[0].level == 0.3


def test_an_effect_carries_its_level_or_defaults():
    s = parse("[sfx: fx_match 0.4]\n")
    assert s.cues[0] == Cue("sfx", name="fx_match", level=0.4)
    assert parse("[sfx: fx_match]").cues[0].level == 0.7


def test_a_pause_with_and_without_a_value():
    assert parse("[pause: 1.5]").cues[0].seconds == 1.5
    assert parse("[pause]").cues[0].seconds is None      # None means the scene pause
    assert parse("[pause: 0]").cues[0].seconds == 0.0


def test_comments_and_blank_lines_are_dropped():
    s = parse("# a comment\n\n#\nسطر\n")
    assert kinds(s) == ["line"]
    assert not s.warnings


def test_the_order_of_cues_is_kept():
    s = parse("[amb: bed_a 0.3]\n#speaker: x\nسطر\n[sfx: fx_a]\n[pause: 1]\nسطر تاني\n")
    assert kinds(s) == ["amb", "line", "sfx", "pause", "line"]


def test_text_keeps_its_punctuation_and_is_trimmed():
    s = parse("   الست قالت: «استنى شوية!»   \n")
    assert s.cues[0].text == "الست قالت: «استنى شوية!»"


def test_an_unknown_directive_is_reported_and_not_read_aloud():
    s = parse("[foo: bar]\nسطر\n")
    assert kinds(s) == ["line"]
    assert len(s.warnings) == 1
    assert "[foo: bar]" in s.warnings[0]


def test_a_bad_pause_value_is_reported_and_not_read_aloud():
    for line in ("[pause: abc]", "[pause: -1]", "[pause:]"):
        s = parse(line + "\nسطر\n")
        assert kinds(s) == ["line"], line
        assert s.warnings, line


def test_an_amb_without_a_name_is_reported():
    s = parse("[amb:]\nسطر\n")
    assert kinds(s) == ["line"]
    assert s.warnings


def test_a_level_outside_zero_to_one_is_clamped_and_reported():
    # it used to be reported and then kept: a bed at 5.0 went into the mix five times too loud,
    # and (see tests/test_cue_values.py) an effect's level never reached the mix at all
    s = parse("[amb: bed_a 5]\n[sfx: fx_a -0.5]\n")
    assert [c.level for c in s.cues] == [1.0]        # -0.5 does not parse, so the line is skipped
    assert any("outside 0..1" in w for w in s.warnings)
    assert any("clamped" in w for w in s.warnings)


def test_a_speaker_directive_without_a_colon_is_reported_as_a_comment():
    s = parse("#speaker host\nسطر\n")
    assert kinds(s) == ["line"]
    assert s.cues[0].speaker == "narrator"
    assert any("no colon" in w for w in s.warnings)


def test_an_empty_speaker_name_falls_back_and_says_so():
    s = parse("#speaker:\nسطر\n")
    assert s.cues[0].speaker == "narrator"
    assert s.warnings


def test_warning_messages_name_the_line_number():
    s = parse("سطر\n[foo]\n")
    assert s.warnings[0].startswith("line 2:")


def test_an_empty_script_has_no_cues():
    assert parse("").cues == []
    assert parse("\n\n\n").cues == []
    assert parse("# only a comment").cues == []


def test_the_title_is_kept():
    assert parse("سطر", title="ep01.txt").title == "ep01.txt"


def test_a_bracket_line_that_is_text_is_not_dropped_if_it_is_not_a_cue_shape():
    # "[١٩٣١]" is not a directive name, so it is treated as a cue typo, not as text
    s = parse("[١٩٣١]\n")
    assert s.warnings


def test_a_pause_longer_than_a_minute_is_clamped_and_reported():
    # `[pause: 150]` is a typo for 1.5, and taken literally it allocates 150 s of zeros up front:
    # an hour-long pause is 350 MB, a day is 8 GB. A beat has a ceiling, and it says so.
    s = parse("[pause: 100000]")
    assert s.cues[0].seconds == MAX_PAUSE_S
    assert any("longer than" in w for w in s.warnings)
    assert parse("[pause: 2.5]").cues[0].seconds == 2.5          # a real pause is untouched
