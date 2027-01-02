"""The NOTICE contradicted itself about the dictionary.

The lexicon section said the files were written from the show's own scripts and that "no
third-party text is stored in them", and the sources section a few lines later listed six open
corpora whose single words are stored there. One of the two was false; the honest statement is
that single words were harvested and running text was not.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def notice():
    return (ROOT / "NOTICE").read_text(encoding="utf-8")


def test_the_lexicon_section_admits_the_harvested_words():
    text = notice()
    assert "No third-party text is stored" not in text
    assert "single words harvested from the open corpora" in text


def test_the_sources_it_points_at_are_in_the_same_file():
    text = notice()
    for source in ("RanaGaber/Egy_AMIYA", "Tatoeba", "fr3on/egyptian-dialogue"):
        assert source in text, source


def test_lahga_carries_the_attribution_its_licence_requires():
    text = notice()
    assert "lahga.fyi" in text, "CC BY-SA 4.0 asks for the source, and the source is lahga.fyi"
    assert "creativecommons.org/licenses/by-sa/4.0" in text
