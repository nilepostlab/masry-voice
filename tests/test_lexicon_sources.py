"""Rolling captions are not said twice, and tags are not words."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lexicon_sources as src        # noqa: E402

VTT = """WEBVTT
Kind: captions
Language: ar

00:00:01.000 --> 00:00:04.000
<v الراوي>الحكاية بدأت في قرية صغيرة

00:00:04.000 --> 00:00:06.000
في قرية صغيرة على طرف الدلتا

00:00:06.000 --> 00:00:08.000
في قرية صغيرة على طرف الدلتا

00:00:08.000 --> 00:00:10.000
وكان فيها واحد اسمه صابر
"""


def test_cue_text_keeps_the_spoken_lines_only():
    cues = src.cue_texts(VTT)
    assert cues[0] == "الحكاية بدأت في قرية صغيرة"
    assert not any("-->" in c for c in cues)
    assert not any(c.isdigit() and len(c) < 3 for c in cues)


def test_a_rolling_repeat_is_not_counted_twice():
    cues = src.cue_texts(VTT)
    assert cues.count("في قرية صغيرة على طرف الدلتا") == 1


def test_tags_do_not_become_words():
    assert "الراوي" not in src.words_of(" ".join(src.cue_texts(VTT)))


def test_the_counts_are_words_a_person_said():
    words = src.words_of(" ".join(src.cue_texts(VTT)))
    # said once on its own cue, and once inside the first line: two, not the three the file holds
    assert words.count("قرية") == 2
    assert "الحكاية" in words and "صابر" in words


def test_diacritics_are_stripped_so_the_key_matches_the_lexicon():
    assert src.words_of("قُولْت الحِكَايَة") == ["قولت", "الحكاية"]
    # and a caption's spelling of the same word compares equal to the script's
    assert src.key_norm("الحكايه") == src.key_norm("الحكاية")
    assert src.key_norm("علي") == src.key_norm("على")
