"""The resume rule in work/assemble_resume.py: skip finished passes, never skip the delivery.

The old rule was "skip any stage whose output exists and is not empty", and the last stage writes the
file that gets delivered. So re-rendering one chunk and rerunning the assembly left yesterday's mp3
in place, with a fresh assembly.json next to it describing a file that was never written. The tests
below hold the two halves of the fix: an intermediate is skipped only while it is newer than what it
was made from, and the delivery file is written every time.

No ffmpeg and no audio: every command is recorded, and each one writes its own output path.
"""
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "work" / "assemble_resume.py"


def load_module():
    spec = importlib.util.spec_from_file_location("assemble_resume_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def assembly(tmp_path, monkeypatch):
    """main() with subprocess.run, ffprobe and ebur128 replaced by recording stubs."""
    module = load_module()
    calls = []

    def fake_run(cmd, check=True, **kwargs):
        calls.append(list(cmd))
        target = cmd[-1]
        if isinstance(target, str) and target.endswith((".wav", ".mp3")):
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            Path(target).write_text("new", encoding="utf-8")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module, "duration", lambda path: 10.0)
    monkeypatch.setattr(module, "run_err",
                        lambda cmd: '{"input_i": "-20.0", "input_tp": "-1.0"} I: -16.0 LUFS')

    parts = tmp_path / "parts"
    parts.mkdir()
    (parts / "chunk-000.wav").write_bytes(b"RIFF")

    def run(out: Path, work: Path):
        calls.clear()
        monkeypatch.setattr(sys, "argv", ["assemble_resume.py",
                                          "--out", str(out), "--work", str(work),
                                          "--intro", str(tmp_path / "no-intro.wav"),
                                          "--parts", str(parts)])
        assert module.main() == 0
        return list(calls)

    return types.SimpleNamespace(run=run, calls=calls, tmp_path=tmp_path)


def delivered(calls, out):
    return [c for c in calls if c[-1] == str(out) and "libmp3lame" in c]


def test_the_delivery_file_is_written_even_when_one_is_already_there(assembly):
    out = assembly.tmp_path / "episode.mp3"
    work = assembly.tmp_path / "final"
    work.mkdir()
    out.write_text("OLD", encoding="utf-8")

    calls = assembly.run(out, work)

    assert delivered(calls, out), "the delivery stage was skipped because the file existed"
    assert out.read_text(encoding="utf-8") == "new"


def test_a_second_run_still_delivers(assembly):
    """Everything is fresh on the second run: the intermediates may be skipped, the master may not."""
    out = assembly.tmp_path / "episode.mp3"
    work = assembly.tmp_path / "final"
    work.mkdir()
    assembly.run(out, work)
    out.write_text("OLD", encoding="utf-8")

    calls = assembly.run(out, work)

    assert delivered(calls, out)
    assert out.read_text(encoding="utf-8") == "new"


def test_a_stale_body_is_rebuilt_when_a_chunk_changed(assembly):
    out = assembly.tmp_path / "episode.mp3"
    work = assembly.tmp_path / "final"
    work.mkdir()
    body = work / "body.wav"
    body.write_text("stale", encoding="utf-8")
    os.utime(body, (1_000_000, 1_000_000))          # older than the chunk, which was just written

    calls = assembly.run(out, work)

    rebuilt = [c for c in calls if c[-1] == str(body)]
    assert rebuilt, "body.wav was reused although a chunk is newer than it"


def test_a_fresh_stage_is_skipped_and_the_final_one_is_not(tmp_path, monkeypatch):
    module = load_module()
    calls = []
    monkeypatch.setattr(module.subprocess, "run",
                        lambda cmd, check=True, **kw: calls.append(list(cmd)))
    source = tmp_path / "in.wav"
    source.write_text("i", encoding="utf-8")
    target = tmp_path / "out.wav"
    target.write_text("o", encoding="utf-8")

    os.utime(target, (1_000_000, 1_000_000))         # older than its input: runs
    module.stage(str(target), ["ffmpeg", str(target)], inputs=[source])
    assert calls, "a stage older than its input has to run"

    calls.clear()
    os.utime(source, (1_000_000, 1_000_000))
    os.utime(target, None)                           # newer than its input: skipped
    module.stage(str(target), ["ffmpeg", str(target)], inputs=[source])
    assert not calls, "a fresh stage should be skipped"

    module.stage(str(target), ["ffmpeg", str(target)], inputs=[source], final=True)
    assert len(calls) == 1, "the delivery stage must run even when it is fresh"
