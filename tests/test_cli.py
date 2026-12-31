"""The command line a first-time user meets."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args, **kw):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    return subprocess.run([sys.executable, "-m", "masry_voice.cli", *args],
                          capture_output=True, text=True, env=env, **kw)


def test_version():
    out = run("--version")
    assert out.returncode == 0
    assert out.stdout.strip().startswith("masry-voice ")


def test_help_lists_the_four_commands():
    out = run("--help")
    assert out.returncode == 0
    for command in ("render", "assets", "voicecheck", "voices"):
        assert command in out.stdout


def test_a_missing_script_is_reported_not_traced():
    out = run("render", "no-such-file.txt")
    assert out.returncode == 2
    assert "script not found" in out.stderr
    assert "Traceback" not in out.stderr


def test_an_unknown_engine_is_a_usage_error():
    out = run("render", "x.txt", "--engine", "nope")
    assert out.returncode == 2
    assert "invalid choice" in out.stderr


def test_the_duck_default_in_the_help_is_the_real_one():
    from masry_voice import mix
    out = run("render", "--help")
    assert f"default {int(mix.DUCK_DB)}" in " ".join(out.stdout.split())


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_assets_builds_the_whole_manifest(tmp_path):
    import json
    manifest = json.load(open(os.path.join(ROOT, "assets", "manifest.json"), encoding="utf-8"))
    out = run("assets", "--out", str(tmp_path))
    assert out.returncode == 0, out.stderr
    built = sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".wav")
    assert built == sorted(a["file"] for a in manifest["assets"])
    assert "built 25 assets" in out.stdout


def test_say_without_text_is_a_usage_error_not_a_traceback():
    out = run("say")
    assert out.returncode != 0
    assert "empty text" in (out.stderr + out.stdout)
    assert "Traceback" not in out.stderr


def test_say_help_lists_its_options():
    out = run("say", "--help")
    assert out.returncode == 0
    for flag in ("--text", "--text-file", "--voice"):
        assert flag in out.stdout


def test_voices_needs_an_engine_that_exists():
    out = run("voices", "--engine", "nope")
    assert out.returncode == 2
