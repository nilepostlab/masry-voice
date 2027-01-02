"""The wheel has to carry every data file the package reads at run time, in the shape it reads it.

Two failures are recorded here, because the same test catches both.

A wheel put `eg.tsv`, `tashkeel-eg.tsv` and `eg-pron.tsv` in `share/masry-voice` and left the
plain layer behind: an installed package loaded 15,048 entries where a checkout loaded 19,963,
and the CI assertion (`n >= 1`) passed on both.

Then the layers that live in a directory were flattened into `share/masry-voice` as well, so
`imported/` and `owned/` were not where `lexicon.load()` looks for them and were dropped without a
word: 133,156 entries installed against 147,035 in the checkout, and CI was red from the commit
that introduced `imported/` until the destinations below were split.

These tests read `pyproject.toml`, rebuild the installed tree in a temp directory exactly as
`[tool.setuptools.data-files]` describes it, and compare what it loads with what the checkout
loads. The end-to-end check in `.github/workflows/ci.yml` does the same thing through a real
`pip install`.
"""
import re
import shutil
from pathlib import Path

import pytest

from masry_voice import lexicon

ROOT = Path(__file__).resolve().parents[1]
SHARE = "share/masry-voice"


def data_files() -> dict[str, list[str]]:
    """The installed destinations and their source globs, from [tool.setuptools.data-files]."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = re.search(r"\[tool\.setuptools\.data-files\]\s*(.*?)(?=\n\[|\Z)", text, re.S)
    assert section, "pyproject.toml has no [tool.setuptools.data-files] section"
    pairs = re.findall(r'^\s*"([^"]+)"\s*=\s*\[(.*?)\]', section.group(1), re.S | re.M)
    assert pairs, "the data-files section names no files"
    return {dest: re.findall(r'"([^"]+)"', body) for dest, body in pairs}


def sources() -> list[tuple[str, Path]]:
    """Every (destination, source file) pair the wheel would install."""
    out = []
    for dest, patterns in data_files().items():
        for pattern in patterns:
            for path in sorted(ROOT.glob(pattern)):
                out.append((dest, path))
    return out


def build_install(tmp_path: Path, flatten: bool = False) -> Path:
    """Write the tree a wheel installs and return the share directory it lands in."""
    share = tmp_path / "prefix" / SHARE
    for dest, path in sources():
        target = share if flatten else tmp_path / "prefix" / dest
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target / path.name)
    return share


def test_every_layer_the_loader_reads_ships_in_the_wheel():
    shipped = {path.name for _, path in sources()}
    wanted = set(lexicon.LAYERS) | {lexicon.UNVERIFIED, lexicon.PLAIN, lexicon.ENGLISH,
                                    lexicon.ENGLISH_HAND, lexicon.ENGLISH_BRIDGE}
    missing = wanted - shipped
    assert not missing, f"the wheel would not carry {sorted(missing)}"


def test_a_layer_in_a_directory_keeps_that_directory_in_the_wheel():
    """`imported/`, `owned/` and `dialects/` are found by directory name, so the destination has
    to keep it. Flattened into share/masry-voice the layer is lost and the count is short."""
    directories = {lexicon.IMPORTED, lexicon.OWNED, lexicon.DIALECTS}
    for dest, path in sources():
        parent = path.parent.name
        if parent not in directories:
            continue
        assert Path(dest).name == parent, (
            f"{path} lives in {parent}/ but the wheel would put it in {dest}, "
            f"where lexicon.load() cannot find it")


def test_every_dialect_layer_ships_too():
    dialects = {p.name for p in (ROOT / "lexicon" / "dialects").glob("*.tsv")}
    assert dialects, "no dialect layers found to check"
    missing = dialects - {path.name for _, path in sources()}
    assert not missing, f"the wheel would not carry {sorted(missing)}"


def test_the_manifest_and_the_recipe_ship_with_the_package():
    shipped = {path.name for _, path in sources()}
    assert {"manifest.json", "sfx-build.sh"} <= shipped


def test_a_listed_file_actually_exists():
    for _, path in sources():
        assert path.exists(), f"pyproject.toml ships {path}, which is not in the repository"


def test_the_installed_tree_loads_every_entry_the_checkout_loads(tmp_path, monkeypatch):
    """The count, not a sample: a lost layer is a table that is quietly smaller."""
    checkout = lexicon.load()
    share = build_install(tmp_path)
    monkeypatch.setattr(lexicon, "DEFAULT", str(share / "eg.tsv"))
    installed = lexicon.load()
    assert len(installed) == len(checkout), (
        f"the installed tree loads {len(installed)} entries, the checkout {len(checkout)}: "
        f"a layer is missing from the wheel")
    assert dict(installed) == dict(checkout)


def test_a_flattened_install_warns_instead_of_going_quiet(tmp_path, monkeypatch):
    """The silence is what let the bug live. A missing layer has to say so."""
    checkout = lexicon.load()
    share = build_install(tmp_path, flatten=True)
    monkeypatch.setattr(lexicon, "DEFAULT", str(share / "eg.tsv"))
    with pytest.warns(RuntimeWarning, match="missing"):
        table = lexicon.load()
    assert len(table) < len(checkout)
