"""What the README promises about the licence has to be what the licence says.

The repository called itself an open pipeline, in the title and in the package metadata, while
LICENSE forbids commercial use, redistribution, and training or evaluating a model on the
material. A reader who takes "open" at its word and builds on it is in breach, and the person who
has to answer for that is the one whose name is on the repository.
"""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(*parts):
    return Path(ROOT, *parts).read_text(encoding="utf-8")


def test_the_readme_says_what_the_licence_allows_before_it_sells_anything():
    readme = read("README.md")
    head = "\n".join(readme.splitlines()[:20])
    assert "Published, not open source" in head
    assert "written permission" in head
    assert "LICENSE" in head


def test_the_title_does_not_call_it_open():
    title = read("README.md").splitlines()[0]
    assert "مفتوح" not in title
    assert "open" not in title.lower()


def test_the_package_metadata_does_not_call_it_open():
    metadata = read("pyproject.toml")
    description = re.search(r'^description = "(.*)"$', metadata, re.M).group(1)
    assert not description.lower().startswith("open"), description
    docstring = read("src", "masry_voice", "__init__.py").splitlines()[0]
    assert "open pipeline" not in docstring, docstring


def test_the_licence_section_says_it_is_not_an_open_source_licence():
    readme = read("README.md")
    assert "not an open-source licence" in readme
    # and the licence file itself still says the same thing about commercial use
    licence = read("LICENSE")
    assert "for any commercial purpose" in licence
    assert "FORKS ON GITHUB" in licence


def test_the_readme_does_not_promise_no_api_key_while_shipping_a_paid_engine():
    readme = read("README.md")
    assert "No paid service, no API key, no quota of ours." not in readme
    assert "gemini" in readme and "your own bill" in readme
