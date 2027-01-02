"""Every source whose material is stored here has an entry, and every entry carries its licence.

BSD-2-Clause, Apache-2.0 and the Creative Commons licences all require the licence itself to travel
with the material, not only its name. `NOTICE` recorded the names; `THIRD-PARTY-LICENSES.md` holds
the terms, and these tests are what keep a new source from arriving without one.

The counts are checked too: a number in the document that no longer matches the file it describes
is worse than no number at all.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "THIRD-PARTY-LICENSES.md"


def text() -> str:
    return DOC.read_text(encoding="utf-8")


def sections() -> dict[str, str]:
    """The numbered entries, keyed by heading."""
    body = text()
    found = re.split(r"^## (?=\d+\. )", body, flags=re.M)[1:]
    return {part.splitlines()[0].strip(): part for part in found}


def rows(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#"))


def imported() -> list[Path]:
    return sorted((ROOT / "lexicon" / "imported").glob("*.tsv"))


def test_the_file_exists_and_the_repository_points_at_it():
    assert DOC.exists(), "THIRD-PARTY-LICENSES.md is missing"
    assert "THIRD-PARTY-LICENSES.md" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "THIRD-PARTY-LICENSES.md" in (ROOT / "NOTICE").read_text(encoding="utf-8")


def test_every_imported_source_is_named():
    """The header of each file in lexicon/imported/ says where its words came from."""
    body = text()
    missing = []
    for path in imported():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# Source:"):
                url = line.split("Source:", 1)[1].strip()
                if url not in body:
                    missing.append(f"{path.name}: {url}")
    assert not missing, f"THIRD-PARTY-LICENSES.md does not name {missing}"


def test_every_lexicon_file_under_someone_elses_licence_is_named():
    body = text()
    files = [p for p in imported()] + [ROOT / "lexicon" / "lahga-arz.tsv"]
    missing = [p.name for p in files if p.name not in body]
    assert not missing, f"THIRD-PARTY-LICENSES.md does not name {missing}"


def test_every_source_a_build_script_names_is_in_the_file():
    """A script that fetches someone's data names it, and that name belongs in the record."""
    body = text()
    missing = []
    for script in sorted((ROOT / "scripts").glob("*.py")):
        for url in re.findall(r"https?://[^\s\"'`)}]+", script.read_text(encoding="utf-8")):
            if len(url.split("/", 3)[-1]) < 2:      # a bare host, or a format string's prefix
                continue
            if url not in body:
                missing.append(f"{script.name}: {url}")
    assert not missing, f"THIRD-PARTY-LICENSES.md does not name {sorted(set(missing))}"


def test_every_entry_carries_its_licence_text():
    entries = sections()
    assert len(entries) >= 5, f"only {len(entries)} entries: a source is missing"
    for heading, body in entries.items():
        assert "**Source:**" in body, f"{heading} has no source"
        assert "**Licence:**" in body, f"{heading} has no licence named"
        quoted = [line for line in body.splitlines() if line.startswith("> ")]
        assert len(quoted) > 20, f"{heading} carries {len(quoted)} quoted lines, not a full licence"


def test_the_counts_match_the_files_they_describe():
    body = text()
    for path in imported() + [ROOT / "lexicon" / "lahga-arz.tsv"]:
        n = rows(path)
        assert f"{n:,}" in body, (
            f"{path.name} holds {n:,} words and THIRD-PARTY-LICENSES.md does not say so")
