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


def test_a_script_that_is_not_text_is_reported_not_traced(tmp_path):
    path = tmp_path / "ep.txt"
    path.write_bytes(b"\x00\x01\xff\xfe binary")
    out = run("render", str(path))
    assert out.returncode != 0
    assert "not UTF-8 text" in out.stderr
    assert "Traceback" not in out.stderr


def test_a_script_path_with_spaces_and_arabic_letters_is_found(tmp_path):
    folder = tmp_path / "مجلد فيه مسافات"
    folder.mkdir()
    script = folder / "حلقة ١.txt"
    script.write_text("سطر\n", encoding="utf-8")
    out = run("render", str(script), "--engine", "nope")
    assert "invalid choice" in out.stderr      # got past the path, stopped at the engine


def test_an_unreadable_script_says_why(tmp_path):
    import os
    path = tmp_path / "ep.txt"
    path.write_text("سطر\n", encoding="utf-8")
    os.chmod(path, 0o000)
    try:
        out = run("render", str(path))
    finally:
        os.chmod(path, 0o644)
    if os.geteuid() == 0:                       # root reads it anyway
        pytest.skip("running as root")
    assert out.returncode != 0
    assert "cannot read" in out.stderr


def test_a_missing_text_file_is_reported_not_traced(tmp_path):
    out = run("say", "--text-file", str(tmp_path / "nope.txt"))
    assert out.returncode != 0
    assert "cannot read" in out.stderr
    assert "Traceback" not in out.stderr


def test_a_text_file_that_is_not_utf8_is_reported_not_traced(tmp_path):
    path = tmp_path / "line.txt"
    path.write_bytes(b"\xff\xfe\x00\xd8 binary")
    out = run("say", "--text-file", str(path))
    assert out.returncode != 0
    assert "not UTF-8" in out.stderr
    assert "Traceback" not in out.stderr


def test_a_voice_the_engine_does_not_have_is_a_message_with_the_list():
    """was a ValueError twenty frames inside torch's speaker-embedding lookup"""
    out = run("render", os.path.join(ROOT, "examples", "ep01_after_midnight.txt"),
              "--engine", "edge", "--voice", "nosuchvoice")
    assert out.returncode != 0
    assert "has no voice 'nosuchvoice'" in out.stderr
    assert "ar-EG-ShakirNeural" in out.stderr          # the list, so the fix is obvious
    assert "Traceback" not in out.stderr


def test_a_voice_map_entry_without_a_voice_is_a_message():
    """--voice-map "elder" mapped the elder to "" and failed in the model, not in the parser"""
    out = run("render", os.path.join(ROOT, "examples", "ep01_after_midnight.txt"),
              "--engine", "edge", "--voice", "ar-EG-ShakirNeural", "--voice-map", "elder")
    assert out.returncode != 0
    assert "has no voice" in out.stderr
    assert "elder=<voice>" in out.stderr
    assert "Traceback" not in out.stderr


def test_the_install_hint_for_voicetut_names_the_backbone_that_is_not_on_pypi():
    """the message used to say 'pip install -r requirements.txt', which does not install omnivoice:
    a GPU user following it looped forever"""
    from masry_voice import cli
    assert "OmniVoice" in cli.INSTALL["voicetut"]
    assert "requirements.txt" in cli.INSTALL["tinyvoca"]


def test_the_default_voice_of_one_engine_is_not_silently_used_on_another():
    """--voice defaults to a tinyvoca name, so `--engine edge` with no --voice now says so here
    instead of failing inside the remote service with an unknown speaker"""
    out = run("render", os.path.join(ROOT, "examples", "ep01_after_midnight.txt"), "--engine", "edge")
    assert out.returncode != 0
    assert "has no voice 'arzcs_male'" in out.stderr


def test_a_script_file_given_to_say_reads_only_the_narration():
    """`say --text-file` handed the whole file to the engine, cue lines included, and the default
    engine ended the render on the first Latin run inside `[amb: bed_village_night 0.28]`."""
    from masry_voice.cli import narrated_text
    raw = ("# a comment\n"
           "[amb: bed_village_night 0.28]\n"
           "#speaker: narrator\n"
           "في أول الليل، قعدنا على السطوح.\n"
           "[sfx: fx_door_creak]\n"
           "#speaker: elder\n"
           "قال لي: ما تقفلش الباب.\n")
    text = narrated_text(raw)
    assert "bed_village_night" not in text and "amb:" not in text
    assert "speaker" not in text and "fx_door_creak" not in text
    assert text.startswith("في أول الليل")
    assert text.endswith("ما تقفلش الباب.")


def test_the_repository_example_survives_say(tmp_path):
    """The first thing a new user does with `say --text-file` is point it at examples/."""
    from masry_voice.cli import narrated_text
    raw = open(os.path.join(ROOT, "examples", "ep01_after_midnight.txt"), encoding="utf-8").read()
    text = narrated_text(raw, "examples/ep01_after_midnight.txt")
    assert len(text.split()) > 20
    assert not any(ch.isascii() and ch.isalpha() for ch in text), "a Latin letter reached the engine"


def test_a_file_of_cues_only_says_so():
    import pytest as _pytest
    from masry_voice.cli import narrated_text
    with _pytest.raises(SystemExit) as caught:
        narrated_text("[amb: bed_village_night 0.28]\n[sfx: fx_door_creak]\n", "cues.txt")
    assert "no narration lines" in str(caught.value)
    assert "cues.txt" in str(caught.value)
