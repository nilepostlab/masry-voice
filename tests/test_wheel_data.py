"""The wheel has to carry every data file the package reads at run time.

A wheel put `eg.tsv`, `tashkeel-eg.tsv` and `eg-pron.tsv` in `share/masry-voice` and left the
plain layer behind: an installed package loaded 15,048 entries where a checkout loaded 19,963,
and the CI assertion (`n >= 1`) passed on both. The effect is silent, because the missing layer
is the one that strips marks off words the reference cannot vocalise.

These read `pyproject.toml` instead of building a wheel, so they run in the normal suite. The
end-to-end check lives in `.github/workflows/ci.yml`, which compares the installed count with the
checkout count.
"""
import re
from pathlib import Path

from masry_voice import lexicon

ROOT = Path(__file__).resolve().parents[1]


def data_files() -> set[str]:
    """The file names the wheel is told to install, from [tool.setuptools.data-files]."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = re.search(r"\[tool\.setuptools\.data-files\]\s*(.*?)(?=\n\[|\Z)", text, re.S)
    assert section, "pyproject.toml has no [tool.setuptools.data-files] section"
    names = re.findall(r'"([^"]+)"', section.group(1))
    # the first string is the destination directory, the rest are source paths
    return {Path(n).name for n in names[1:]}


def test_every_layer_the_loader_reads_ships_in_the_wheel():
    wanted = set(lexicon.LAYERS) | {lexicon.UNVERIFIED, lexicon.PLAIN, lexicon.ENGLISH}
    missing = wanted - data_files()
    assert not missing, f"the wheel would not carry {sorted(missing)}"


def test_every_dialect_layer_ships_too():
    dialects = {p.name for p in (ROOT / "lexicon" / "dialects").glob("*.tsv")}
    assert dialects, "no dialect layers found to check"
    missing = dialects - data_files()
    assert not missing, f"the wheel would not carry {sorted(missing)}"


def test_the_manifest_and_the_recipe_ship_with_the_package():
    assert {"manifest.json", "sfx-build.sh"} <= data_files()


def test_a_listed_file_actually_exists():
    for name in data_files():
        found = list(ROOT.glob(f"**/{name}"))
        assert found, f"pyproject.toml ships {name}, which is not in the repository"
