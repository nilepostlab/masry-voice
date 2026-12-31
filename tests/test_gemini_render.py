"""The chunker has to respect the API's limits, and it must never send a cue line to be read.

Arabic costs two UTF-8 bytes per character, so a 3000-character limit is 6000 bytes: a chunker
that only counts characters sends requests the API rejects. And a script written for this
pipeline carries `[amb: ...]` and `#speaker: ...` lines, which an API that reads the transcript
verbatim would speak out loud.
"""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def renderer():
    path = os.path.join(ROOT, "scripts", "gemini_render.py")
    spec = importlib.util.spec_from_file_location("gemini_render", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_chunk_fits_the_character_and_the_byte_limit(renderer):
    text = "كلمة تانية في الجملة، وأنا ماشي في الشارع اللي ما فيهوش حد. " * 200
    parts = renderer.chunks(text, 3000)
    assert parts
    for part in parts:
        assert renderer._fits(part, 3000, 4000), (len(part), len(part.encode("utf-8")))


def test_a_word_longer_than_the_limit_is_still_cut_inside_the_limits(renderer):
    parts = renderer.chunks("ا" * 7000, 3000)
    assert len(parts) > 1
    for part in parts:
        assert renderer._fits(part, 3000, 4000)


def test_cue_lines_never_reach_the_api(renderer):
    script = "#speaker: narrator\n[amb: bed_cemetery 0.26]\nاسمي كامل.\n\n[sfx: fx_door_slam]\nسطر تاني."
    assert renderer.narration_only(script) == "اسمي كامل.\n\nسطر تاني."
