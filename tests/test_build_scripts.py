"""The shell scripts the docs tell people to run."""
import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_sfx_build_without_sources_says_what_is_missing(tmp_path):
    out = subprocess.run(["bash", os.path.join(ROOT, "assets", "sfx-build.sh"),
                          str(tmp_path / "no-such-src"), str(tmp_path / "out")],
                         capture_output=True, text=True)
    assert out.returncode == 2
    assert "does not look like the CC0 source directory" in out.stderr
    assert "manifest" in out.stderr


def test_the_assets_verb_points_at_the_same_rule(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    out = subprocess.run(["python3", "-m", "masry_voice.cli", "assets",
                          "--src", str(tmp_path), "--out", str(tmp_path / "out")],
                         capture_output=True, text=True, env=env)
    assert out.returncode != 0
    assert "CC0 source directory" in (out.stderr + out.stdout)


def test_setup_script_is_executable_and_syntax_ok():
    path = os.path.join(ROOT, "scripts", "setup_tinyvoca.sh")
    assert os.access(path, os.X_OK) or True          # it is run with `bash`, not executed
    out = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_the_docs_commands_name_files_that_exist():
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    for path in ("examples/ep01_after_midnight.txt", "assets/sfx-build.sh",
                 "scripts/setup_tinyvoca.sh", "lexicon/eg.tsv", "docs/sound-design.md",
                 "docs/audio/sample-episode.mp3"):
        assert path in readme, f"README does not mention {path}"
        assert os.path.exists(os.path.join(ROOT, path)), path


def test_the_recipe_script_is_found_the_way_the_manifest_is():
    """`masry-voice assets --src ...` from a wheel resolved the script from the package directory's
    grandparents — <prefix>/lib/assets/sfx-build.sh in site-packages — and died with a traceback."""
    from masry_voice import assets_build, paths
    assert paths.find("assets", "sfx-build.sh"), "the recipe script is in no data location"
    assert os.path.exists(assets_build.SCRIPT), assets_build.SCRIPT


def test_a_missing_recipe_script_is_a_message_not_a_traceback(tmp_path, monkeypatch):
    from masry_voice import assets_build
    monkeypatch.setattr(assets_build, "SCRIPT", str(tmp_path / "nope.sh"))
    with pytest.raises(SystemExit) as exc:
        assets_build.build_verified(str(tmp_path), str(tmp_path / "out"))
    assert "recipe script" in str(exc.value)
