"""The documentation has to agree with the code.

Every one of these caught a real drift on 31 Dec 2026: the duck depth was three different
numbers, the asset count was stale, and LICENSE was not the licence.
"""
import json
import os
import re

import pytest

from masry_voice import mix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


def manifest():
    return json.loads(read("assets", "manifest.json"))


def test_the_readme_table_and_the_code_agree_on_the_duck_depth():
    assert f"| `DUCK_DB` | {int(mix.DUCK_DB)} |" in read("README.md")


def test_the_readme_diagram_agrees_on_the_duck_depth():
    assert f"ducked {int(mix.DUCK_DB)} dB" in read("README.md")


def test_the_example_script_agrees_on_the_duck_depth():
    assert f"{int(mix.DUCK_DB)} dB" in read("examples", "ep01_after_midnight.txt")


def test_the_sound_design_sheet_agrees_on_the_duck_depth():
    assert f"DUCK_DB = {int(mix.DUCK_DB)}" in read("docs", "sound-design.md")


def test_the_other_mix_values_in_the_readme_match_the_code():
    readme = read("README.md")
    assert f"| `DUCK_FLOOR_DB` | {int(mix.DUCK_FLOOR_DB)} |" in readme
    assert f"| `SFX_GAIN` | {mix.SFX_GAIN} |" in readme
    assert f"| `SFX_DUCK_DB` | {int(mix.SFX_DUCK_DB)} |" in readme


def test_the_asset_count_in_the_docs_matches_the_manifest():
    count = len(manifest()["assets"])
    for path in ("README.md", "docs/assets.md"):
        text = read(*path.split("/"))
        assert f"{count} files" in text or f"{count} ambience/effect files" in text, path
        assert "23 files" not in text, f"{path} still says 23"


def test_the_manifest_is_well_formed():
    m = manifest()
    assets = m["assets"]
    names = [a["file"] for a in assets]
    assert len(names) == len(set(names)), "duplicate asset file names"
    for a in assets:
        assert a["file"].endswith(".wav")
        assert a["what"] and a["duration_s"] > 0
        assert isinstance(a["synthesised"], bool)
        assert re.fullmatch(r"[0-9a-f]{64}", a["sha256"]), a["file"]


def test_every_sampled_asset_names_a_cc0_source_with_a_page():
    m = manifest()
    for a in m["assets"]:
        for src in a["sources"]:
            assert src["license"] == "CC0", a["file"]
            assert src["license_verified_on_page"].startswith("https://freesound.org/s/"), a["file"]
            assert src["creator"] and src["title"]


def test_every_manifest_entry_has_a_recipe():
    # a stand-in generator with no branch for a name falls back to generic noise
    source = read("src", "masry_voice", "assets_build.py")
    for a in manifest()["assets"]:
        name = a["file"].replace(".wav", "")
        assert f'"{name}"' in source, f"no synthesise() recipe for {name}"


def test_the_licence_is_the_licence_not_just_its_appendix():
    text = read("LICENSE")
    assert "Apache License" in text
    assert "END OF TERMS AND CONDITIONS" in text
    assert "Scope note" in text
    assert "CC0" in text
    assert "GPL-3.0" in text


def test_the_readme_says_how_to_install_and_what_is_needed():
    readme = read("README.md")
    assert "pip install -e ." in readme          # the step that was missing
    assert "ffmpeg" in readme
    assert "cmake" in readme


def test_the_readme_documents_every_command_the_cli_has():
    readme = read("README.md")
    for command in ("render", "assets", "say", "voices", "voicecheck"):
        assert f"masry_voice.cli {command}" in readme, command


def test_the_readme_names_what_it_cannot_do():
    assert "What it cannot do yet" in read("README.md")


def test_the_script_format_documents_every_cue_the_parser_accepts():
    text = read("README.md") + read("src", "masry_voice", "script.py")
    for cue in ("[amb:", "[sfx:", "[pause", "#speaker:"):
        assert cue in text, cue


def test_pyproject_is_valid_and_says_what_the_package_is():
    tomllib = pytest.importorskip("tomllib")     # 3.11+; CI runs 3.11
    project = tomllib.loads(read("pyproject.toml"))["project"]
    assert project["name"] == "masry-voice"
    assert project["readme"] == "README.md"
    assert project["license"]["text"] == "Apache-2.0"
    assert project["urls"]["Homepage"].endswith("masry-voice")
    assert project["scripts"]["masry-voice"] == "masry_voice.cli:main"


def test_ci_runs_the_tests_and_builds_the_library():
    ci = read(".github", "workflows", "ci.yml")
    assert "pytest" in ci
    assert "masry_voice.cli assets" in ci
