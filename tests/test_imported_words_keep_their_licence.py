"""The harvested words live in their own files, under the licences they came with.

The dictionary mixed words written here with single words taken from Apache-2.0 and CC BY
corpora. One licence over the lot would have narrowed the imported ones, which their licences do
not allow. The separation is the fix, and this test keeps it separated.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
IMPORTED = ROOT / "lexicon" / "imported"

EXPECTED = {
    "egy-amiya.tsv": ("Apache License 2.0", "RanaGaber/Egy_AMIYA"),
    "fr3on.tsv": ("CC BY 4.0", "fr3on/egyptian-dialogue"),
    "tatoeba.tsv": ("CC BY 2.0", "tatoeba.org"),
}


def test_every_source_has_its_own_file_with_its_licence_in_the_header():
    for name, (licence, source) in EXPECTED.items():
        path = IMPORTED / name
        assert path.is_file(), f"{name} is missing"
        header = "".join(path.read_text(encoding="utf-8").splitlines(keepends=True)[:12])
        assert licence in header, f"{name} does not name {licence}"
        assert source in header, f"{name} does not name its source"


def test_the_imported_files_say_the_repository_did_not_licence_them():
    for name in EXPECTED:
        header = (IMPORTED / name).read_text(encoding="utf-8")[:1200]
        assert "NOT under the repository's" in header


def test_the_base_dictionary_no_longer_holds_a_word_that_came_from_a_source():
    imported = set()
    for name in EXPECTED:
        for line in (IMPORTED / name).read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                imported.add(line.split("\t")[0])
    base = {
        line.split("\t")[0]
        for line in (ROOT / "lexicon" / "eg-pron.tsv").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    }
    overlap = imported & base
    assert not overlap, f"{len(overlap)} words are in both, e.g. {sorted(overlap)[:5]}"
