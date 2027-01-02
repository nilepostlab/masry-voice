"""The dialect layers: stacking one over the dictionary, and reaching a render.

`lexicon/dialects/` held 3,370 lines of layer data and nothing could load them: `load(path)`
replaces the whole stack, so the only way to use a dialect file was to lose the 15,000-word
dictionary with it. `load(dialect=...)` stacks the layer on top instead, which is what the
directory's own README always said it did.
"""
import os
from pathlib import Path

import pytest

from masry_voice import lexicon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_a_dialect_reading_wins_over_the_cairene_one():
    base = lexicon.load()
    saidi = lexicon.load(dialect="saidi")
    assert base["حاجة"] == "حَاجَة"
    assert saidi["حاجة"] == "حَاگَة"


def test_cairo_is_the_base_and_changes_nothing():
    assert lexicon.load(dialect="cairo") == lexicon.load()


def test_every_draft_layer_overrides_and_never_adds():
    """A dialect file holds only the words whose reading differs; a word it does not have keeps
    the Cairene reading rather than disappearing."""
    base = lexicon.load()
    for path in sorted(Path(ROOT, "lexicon", "dialects").glob("*.tsv")):
        layer = lexicon._read(str(path))
        if not layer:
            continue
        stacked = lexicon.load(dialect=path.stem)
        assert len(stacked) == len(base), f"{path.stem} added or dropped words"
        for key, value in layer.items():
            assert stacked[key] == value, (path.stem, key)
        for key in base:
            if key not in layer:
                assert stacked[key] == base[key], (path.stem, key)


def test_an_unknown_dialect_names_the_ones_that_exist():
    with pytest.raises(SystemExit) as caught:
        lexicon.load(dialect="nubian")
    message = str(caught.value)
    assert "nubian" in message
    assert "saidi" in message and "sinai" in message


def test_a_render_uses_the_dialect_reading(engine):
    from masry_voice import episode
    from masry_voice.script import parse
    episode.build(parse("حاجة واحدة\n"), engine, {"narrator": "stub_male"}, ".",
                  log=lambda *a: None, dialect="saidi")
    said = " ".join(engine.texts)
    assert "حَاگَة" in said
    assert "حَاجَة" not in said


def test_the_say_command_passes_the_dialect_to_the_lexicon(monkeypatch, tmp_path):
    import numpy as np
    from masry_voice import cli
    from masry_voice import say as say_mod

    seen = {}

    def fake_load(path=None, **kw):
        seen["path"] = path
        seen.update(kw)
        return {"حاجة": "حَاگَة"}

    monkeypatch.setattr("masry_voice.lexicon.load", fake_load)
    monkeypatch.setattr(say_mod, "say", lambda *a, **k: np.zeros(240, dtype=np.float32))
    assert cli.main(["say", "--text", "حاجة", "--dialect", "saidi", "--engine", "edge",
                     "-o", str(tmp_path / "x.wav")]) == 0
    assert seen["dialect"] == "saidi"
