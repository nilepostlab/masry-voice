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


def test_the_docs_point_at_the_dictionary_and_the_script_that_counts_it():
    # the docs said 1,703 while the file held 6,962, then 6,962 while it held 19,000: a count copied
    # into prose goes stale the week a word is added, so the docs name the file and the script that
    # prints its count, and no page states a size that has to be maintained by hand
    for parts in (("README.md",), ("docs", "lexicon.md")):
        text = read(*parts)
        assert "lexicon/eg-pron.tsv" in text, parts
        assert "scripts/build_eg_lexicon.py" in text, parts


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


LICENCE_SHA256 = "44a8a1438d02e30184ee11b2b2875a079a246ad812680d3f6bfff72d53b97dcd"


def test_the_licence_is_the_one_unified_text():
    """One licence covers the code, the dictionary and the docs, and it says what it means."""
    import hashlib
    text = read("LICENSE")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == LICENCE_SHA256, (
        "LICENSE is not the unified text. If the change is deliberate, update LICENCE_SHA256 here "
        "and carry the same file to idea-to-publish.")
    assert text.startswith("masry-voice and idea-to-publish licence")
    assert "Version 2.0" in text
    # the clauses the show depends on, so a rewrite cannot quietly drop one
    assert "for any commercial purpose" in text
    assert "train, fine-tune, distil, evaluate or benchmark any machine-learning model" in text
    assert "redistribute, publish, sublicense" in text
    assert "FORKS ON GITHUB" in text
    assert "CC BY-SA 4.0" in text and "CC0" in text


def test_no_second_licence_hides_in_the_metadata():
    # the package said Apache-2.0 once while LICENSE said the opposite; this keeps it at one
    metadata = read("pyproject.toml")
    assert "Apache" not in metadata
    assert 'license = { file = "LICENSE" }' in metadata


def test_the_notice_names_the_same_licence():
    assert "masry-voice and idea-to-publish licence, version 2.0" in read("NOTICE")


def test_the_license_file_names_the_rights_holder():
    license_path = os.path.join(ROOT, "LICENSE")
    assert os.path.isfile(license_path), "LICENSE file is missing"
    text = read("LICENSE")
    copyright_line = next(
        (line for line in text.splitlines() if line.lower().startswith("copyright")),
        None,
    )
    assert copyright_line is not None, "LICENSE has no copyright line"
    assert "nilepostlab" in copyright_line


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


def toml_module():
    """`tomllib` on 3.11+, `tomli` on 3.10 — the interpreter requirements-lock.txt is built with.

    This used to be `pytest.importorskip("tomllib")`, which skipped the test on 3.10 and only ran
    it on CI's 3.11. tomli is already pinned in requirements-lock.txt for exactly this, so the
    test can run wherever the suite runs.
    """
    try:
        import tomllib
        return tomllib
    except ModuleNotFoundError:
        try:
            import tomli as tomllib
            return tomllib
        except ModuleNotFoundError as exc:      # pragma: no cover - a broken environment
            raise RuntimeError(
                "this test needs tomllib (3.11+) or tomli; install requirements-lock.txt") from exc


def test_pyproject_is_valid_and_says_what_the_package_is():
    project = toml_module().loads(read("pyproject.toml"))["project"]
    assert project["name"] == "masry-voice"
    assert project["readme"] == "README.md"
    # the package ships the repository's own licence, not an OSI one. This assertion used to
    # demand "Apache-2.0" while LICENSE forbids commercial use, so it locked the contradiction in.
    assert project["license"] == {"file": "LICENSE"}
    assert not any("OSI Approved" in c for c in project["classifiers"])
    assert project["urls"]["Homepage"].endswith("masry-voice")
    assert project["scripts"]["masry-voice"] == "masry_voice.cli:main"


def test_ci_runs_the_tests_and_builds_the_library():
    ci = read(".github", "workflows", "ci.yml")
    assert "pytest" in ci
    assert "masry_voice.cli assets" in ci


# --- numbers that belong to a file, not to a writer -------------------------------
# The docs used to state counts by hand and drifted from the files they described. These read
# the number out of the thing it describes, so the only way to make them wrong is to change the
# artefact without touching the sentence.

def example_counts():
    from masry_voice.script import parse
    kinds = [c.kind for c in parse(read("examples", "ep01_after_midnight.txt")).cues]
    return kinds.count("line"), kinds.count("amb"), kinds.count("sfx")


def test_the_sample_render_in_the_readme_matches_the_example_script():
    lines, beds, effects = example_counts()
    assert f"script: {lines} lines, {beds} beds, {effects} effects" in read("README.md")


def test_the_prose_effect_count_matches_the_example_script():
    _, _, effects = example_counts()
    words = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four"}
    assert f"{words[effects]} effects where the story has an event" in read("README.md")


def test_the_asset_split_in_the_docs_matches_the_manifest():
    assets = manifest()["assets"]
    beds = [a for a in assets if a["file"].startswith("bed")]
    effects = [a for a in assets if a["file"].startswith("fx")]
    assert len(beds) + len(effects) == len(assets)
    assert f"{len(beds)} beds, {len(effects)} effects" in read("docs", "assets.md")
    assert f"{len(beds)} beds" in read("README.md")


def test_the_setup_script_pins_the_revision_it_compiles():
    text = read("scripts", "setup_tinyvoca.sh")
    assert re.search(r'REV="[0-9a-f]{40}"', text), "no pinned revision"
    calls = re.findall(r"snapshot_download\([^)]*\)", text)
    assert calls, "the script should fetch the checkpoint through snapshot_download"
    for call in calls:
        assert "revision" in call, f"unpinned download: {call}"


def test_the_lock_pins_and_the_package_does_not():
    lock = read("requirements-lock.txt")
    pinned = [l for l in lock.splitlines() if l and not l.startswith("#")]
    assert pinned and all("==" in l for l in pinned)
    assert "==" not in read("pyproject.toml"), "a lock leaked into the package metadata"
