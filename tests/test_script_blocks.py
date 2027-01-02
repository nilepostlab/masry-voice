"""The studio writes blocks; the renderer reads them without reading the furniture.

`c01 | الراوي (٣٥ سنة، هادي) | النص` is how idea-to-publish documents a script. Read as plain
narration it speaks the block id and the character's age aloud, which is what a listener heard
before this existed.
"""
from masry_voice import script


def lines(text):
    return [c for c in script.parse(text).cues if c.kind == "line"]


def test_a_block_line_is_a_line_of_speech_without_the_id_or_the_note():
    cues = lines("c01 | الراوي (٣٥ سنة، هادي، بيحكي حد) | أول سطر من الحكاية.")
    assert len(cues) == 1
    assert cues[0].speaker == "الراوي"
    assert cues[0].text == "أول سطر من الحكاية."


def test_a_block_without_a_note_works_too():
    cues = lines("c07 | سلمى | الباب اتقفل لوحده.")
    assert cues[0].speaker == "سلمى"
    assert cues[0].text == "الباب اتقفل لوحده."


def test_the_old_form_still_reads_as_narration():
    cues = lines("الحكاية بدأت سنة ١٩٣١.")
    assert cues[0].speaker == "narrator"
    assert cues[0].text == "الحكاية بدأت سنة ١٩٣١."


def test_a_pipe_inside_the_text_stays_in_the_text():
    cues = lines("c02 | الراوي | قال لي: إنت | أنا، ومش عارف.")
    assert cues[0].text == "قال لي: إنت | أنا، ومش عارف."


def test_a_block_with_no_text_is_a_warning_not_a_silent_line():
    parsed = script.parse("c03 | الراوي |")
    assert not [c for c in parsed.cues if c.kind == "line"]
    assert any("no text" in w for w in parsed.warnings)


def test_a_speaker_change_still_governs_the_plain_lines_after_it():
    cues = lines("#speaker: سلمى\nسطر عادي.")
    assert cues[0].speaker == "سلمى"
