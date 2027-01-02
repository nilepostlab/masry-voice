"""Every workflow and every script is named in the index.

Twenty-seven of thirty-four workflows and most of the scripts were documented nowhere: the only
way to learn what one did was to open it. The index is generated, and this test is what makes a
new file show up in it.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_every_workflow_is_in_the_index():
    index = (ROOT / "docs" / "workflows.md").read_text(encoding="utf-8")
    missing = [p.name for p in sorted((ROOT / ".github" / "workflows").glob("*.yml"))
               if p.name not in index]
    assert not missing, f"docs/workflows.md does not name: {missing}"


def test_every_script_is_in_the_index():
    index = (ROOT / "docs" / "scripts.md").read_text(encoding="utf-8")
    missing = [p.name for p in sorted((ROOT / "scripts").glob("*"))
               if p.suffix in {".py", ".sh"} and p.name not in index]
    assert not missing, f"docs/scripts.md does not name: {missing}"
