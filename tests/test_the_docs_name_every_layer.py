"""The documentation has to list the layers the loader reads, and the file it points at must exist.

The layers table in docs/lexicon.md stopped at five files while the loader reads eight, and
scripts/legal_data.py told the reader that each source keeps a note in LICENSES-voice-data.md —
a file that was never written.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
LEXICON = ROOT / "lexicon"


def test_every_lexicon_layer_is_in_the_table():
    doc = (ROOT / "docs" / "lexicon.md").read_text(encoding="utf-8")
    missing = [p.name for p in sorted(LEXICON.glob("*.tsv")) if p.name not in doc]
    assert not missing, f"docs/lexicon.md does not name: {missing}"


def test_the_voice_data_record_exists():
    assert (ROOT / "LICENSES-voice-data.md").is_file()
    text = (ROOT / "LICENSES-voice-data.md").read_text(encoding="utf-8")
    assert "omnilingual" in text and "fleurs" in text
    assert "MrEzzat/saidi-dialect-speech" in text


def test_the_readme_does_not_carry_its_own_copy_of_the_coverage_measurement():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "1,703" not in readme, "the measurement lives in docs/lexicon.md; a second copy drifts"
