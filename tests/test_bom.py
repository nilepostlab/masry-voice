"""A byte-order mark must not turn the first line of a script into narration.

Windows editors (Notepad, Word, a copy-paste out of Excel) write a UTF-8 BOM. Read as plain utf-8
that mark is the first character of line 1, so `#speaker: elder` on line 1 stops matching
`startswith("#speaker:")`: it becomes a spoken line containing the directive itself, and every line
below it keeps the previous voice. The render is clean, the text is wrong, and nothing warns.
"""
import numpy as np

from masry_voice import cli, episode, script
from masry_voice.render import SR

from conftest import StubEngine

SCRIPT = "#speaker: elder\nأول سطر\n#speaker: narrator\nسطر تاني\n"


def write(tmp_path, text: str, bom: bool = True):
    path = tmp_path / ("bom.txt" if bom else "plain.txt")
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    return str(path)


def test_read_drops_the_bom(tmp_path):
    text = script.read(write(tmp_path, SCRIPT))
    assert not text.startswith("\ufeff")
    assert text.startswith("#speaker: elder")


def test_the_first_directive_still_directs(tmp_path):
    parsed = script.parse(script.read(write(tmp_path, SCRIPT)))
    assert [c.speaker for c in parsed.cues] == ["elder", "narrator"]
    assert [c.text for c in parsed.cues] == ["أول سطر", "سطر تاني"]
    assert not any("\ufeff" in c.text or c.text.startswith("#") for c in parsed.cues)


def test_a_file_without_a_bom_reads_the_same(tmp_path):
    assert script.read(write(tmp_path, SCRIPT, bom=False)) == SCRIPT


def test_the_render_speaks_the_first_line_in_the_right_voice(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    path = write(tmp_path, SCRIPT)
    out = tmp_path / "ep.wav"
    eng = StubEngine()
    episode.run(path, str(out), eng, {"narrator": "stub_male", "elder": "stub_female"},
                assets_dir=str(assets), log=lambda *_: None)
    assert eng.calls[0][1] == "stub_female", eng.calls
    assert eng.calls[1][1] == "stub_male", eng.calls
    assert not any("\ufeff" in text or "#speaker" in text for text, _ in eng.calls), eng.calls


def test_say_from_a_bom_text_file_does_not_speak_the_directive(tmp_path):
    """`say --text-file` goes through the parser too, so the same mark reached the model there."""
    path = write(tmp_path, SCRIPT)
    text = cli.narrated_text(cli._read_text_file(path), path)
    assert "#speaker" not in text
    assert "\ufeff" not in text
    assert text == "أول سطر سطر تاني"
