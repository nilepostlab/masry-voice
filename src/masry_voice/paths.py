"""Where the data files live.

Three layouts have to work: a source checkout (`pip install -e .`, which is what the README
says), a wheel installed into an environment, and `pip install --user`. A wheel puts the lexicon
and the manifest in `<prefix>/share/masry-voice/`, because they are data the package reads, not
modules it imports. `--user` puts them in the user base instead — `~/.local/share/masry-voice` —
which is not `sys.prefix`, so that install needs its own candidate: without it the lexicon loaded
empty and every pronunciation fix was silently off, which is the failure the wheel's share dir was
added to prevent.
"""
from __future__ import annotations
import site
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
CHECKOUT = PACKAGE.parents[1]        # <repo>/src/masry_voice -> <repo>
SHARE = Path(sys.prefix) / "share" / "masry-voice"
USER_SHARE = Path(site.USER_BASE) / "share" / "masry-voice" if site.USER_BASE else None


def candidates(*parts: str):
    """Every place a data file may be, most specific first.

    The installed tree drops the top-level directory name: `lexicon/dialects/saidi.tsv` ships as
    `share/masry-voice/dialects/saidi.tsv`, keeping the layer's own directory because that is how
    the loader finds it. A wheel built before that kept every file flat in `share/masry-voice`, so
    that shape is still tried.
    """
    yield CHECKOUT.joinpath(*parts)                 # a source checkout
    if len(parts) > 1:
        yield SHARE.joinpath(*parts[1:])            # a wheel, keeping the layer's directory
        yield SHARE / Path(*parts).name             # a wheel that kept every file flat
    if USER_SHARE is not None:
        if len(parts) > 1:                          # pip install --user, the same two shapes
            yield USER_SHARE.joinpath(*parts[1:])
        yield USER_SHARE / Path(*parts).name
    yield Path.cwd().joinpath(*parts)               # run from somewhere else


def find(*parts: str) -> Path | None:
    for path in candidates(*parts):
        if path.exists():
            return path
    return None
