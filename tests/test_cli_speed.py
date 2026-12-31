"""The pace flag has to reach the engine from the command line, not only from the library.

`say.say(..., speed=)` worked while `masry-voice say --speed 1.1` quietly spoke at 1.0, because
the CLI parsed the flag and never passed it on. These tests run the real argument parser in a
subprocess against an engine that writes down the pace it was handed.
"""
import os
import subprocess
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")

RUNNER = textwrap.dedent('''
    import sys
    import numpy as np
    import masry_voice.engines as engines

    class Recording:
        voices = ["arzcs_male"]

        def __init__(self, *a, **kw):
            pass

        def speak(self, text, voice="arzcs_male", speed=1.0):
            with open(sys.argv[1], "w", encoding="utf-8") as fh:
                fh.write(repr(speed))
            return np.zeros(2400, dtype=np.float32)

    engines.ENGINES["tinyvoca"] = Recording
    from masry_voice.cli import main
    raise SystemExit(main(["say", "--text", "سطر واحد", "--engine", "tinyvoca",
                           "-o", sys.argv[2], *sys.argv[3:]]))
''')


def _pace(tmp_path, *extra):
    runner = tmp_path / "runner.py"
    runner.write_text(RUNNER, encoding="utf-8")
    log = tmp_path / "speed.txt"
    out = tmp_path / "out.wav"
    env = dict(os.environ, PYTHONPATH=SRC)
    proc = subprocess.run([sys.executable, str(runner), str(log), str(out), *extra],
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    assert out.exists(), "the CLI did not write the audio file"
    return float(log.read_text(encoding="utf-8"))


def test_speed_reaches_the_engine_from_the_command_line(tmp_path):
    assert _pace(tmp_path, "--speed", "1.1") == 1.1


def test_a_faster_pace_is_passed_through_unchanged(tmp_path):
    assert _pace(tmp_path, "--speed", "1.5") == 1.5


def test_the_default_pace_is_one(tmp_path):
    assert _pace(tmp_path) == 1.0
