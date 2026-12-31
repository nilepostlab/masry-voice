"""Where the data files live.

Two layouts have to work: a source checkout (`pip install -e .`, which is what the README
says) and an installed wheel. A wheel puts the lexicon and the manifest in
`<prefix>/share/masry-voice/`, because they are data the package reads, not modules it imports.
"""
from __future__ import annotations
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
CHECKOUT = PACKAGE.parents[1]        # <repo>/src/masry_voice -> <repo>
SHARE = Path(sys.prefix) / "share" / "masry-voice"


def candidates(*parts: str):
    """Every place a data file may be, most specific first."""
    yield CHECKOUT.joinpath(*parts)                 # a source checkout
    yield SHARE / Path(*parts).name                 # an installed wheel
    yield Path.cwd().joinpath(*parts)               # run from somewhere else


def find(*parts: str) -> Path | None:
    for path in candidates(*parts):
        if path.exists():
            return path
    return None
