"""The pronunciation lexicon: the words the engine would otherwise read its own way.

The front end reads the marks on a word, so the cheapest fix is to change the spelling we hand
it: «ميت» is read "meet", «مَيِّت» is read "mayyit"-ish. One line per problem word, no model
change, no retraining.

Three layers, merged in a fixed order so a broad list never silently overrules a measured fix:

    lexicon/eg.tsv          entries verified against the phonemiser, each with its reading
    lexicon/tashkeel-eg.tsv the hand diacritics that fixed Higgs on the show's own text
    lexicon/eg-pron.tsv     the Egyptian dictionary, verified against the front end's phonemes

The first layer wins. A file named with `load(path)` replaces the whole stack, which is what the
render and audit workflows do when they pass `--lexicon` explicitly.

One more file sits outside the stack: `lexicon/eg-pron.unverified.tsv` holds candidate readings
that no reference has confirmed. It is never merged silently. Pass `include_unverified=True` to
`load()` when a run should use the candidates too.
"""
from __future__ import annotations
import os
import re
import sys

from . import paths

# highest precedence first
LAYERS = ("eg.tsv", "tashkeel-eg.tsv", "eg-pron.tsv")
UNVERIFIED = "eg-pron.unverified.tsv"
DEFAULT = str(paths.find("lexicon", "eg.tsv") or paths.CHECKOUT / "lexicon" / "eg.tsv")
_warned = False

# a word is a run of Arabic letters; the marks are not part of the boundary, so a key still
# matches a word that already carries some diacritics.
# The class has to reach past the core letters: the dialect spellings use پ چ ژ ڤ گ (U+06xx) for
# sounds Cairene writes another way, and a word carrying one of them is still one word. Left out,
# a short key like «لب» matches inside «گلب» and the reading comes out wrong.
LETTERS = "\u0621-\u064A\u0671\u067E\u0686\u0698\u06A4\u06A5\u06AF\u06CC\u06D2"
_BOUND_L = r"(?<![" + LETTERS + r"])"
_BOUND_R = r"(?![" + LETTERS + r"])"

# The marks sit between the letters of a word, so a bare key never lines up with a vocalised
# word in the text. Every key letter is followed by an optional run of marks, and the match is
# read back through `bare()` to find the entry it belongs to.
MARKS = "\u064B-\u0652\u0653-\u0655\u0656-\u065F\u0670\u0640"
_GAP = "[" + MARKS + "]*"
_MARK_RE = re.compile("[" + MARKS + "]")


def bare(text: str) -> str:
    """A word with its marks and its tatweel removed: the form a key is written in."""
    return _MARK_RE.sub("", text)


class Table(dict):
    """A dict that remembers its compiled matcher.

    A thousand entries run one regex per entry per line, and an episode is a few hundred lines of
    several pieces each: that is a second or more of pure matching. One alternation, longest key
    first, is a single pass.
    """
    _re = None


def _read(path: str) -> dict[str, str]:
    table: dict[str, str] = {}
    if not path or not os.path.exists(path):
        return table
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
                table[parts[0].strip()] = parts[1].strip()
    return table


def load(path: str | None = None, include_unverified: bool = False) -> dict[str, str]:
    """The merged lexicon, or one file when `path` names it.

    `include_unverified` adds lexicon/eg-pron.unverified.tsv, whose entries no reference has
    confirmed. It is off by default so a run never picks up an unchecked reading by accident.
    """
    global _warned
    if path:
        return _read(path)
    base = os.path.dirname(DEFAULT)          # a checkout and a wheel both keep the layers together
    table = Table()
    for name in reversed(LAYERS):            # lowest precedence first, so eg.tsv lands last
        table.update(_read(os.path.join(base, name)))
    if include_unverified:                   # lowest precedence of all: a confirmed line wins
        for key, value in _read(os.path.join(base, UNVERIFIED)).items():
            table.setdefault(key, value)
    if not table and not _warned:
        # every pronunciation fix silently gone is a broken install, not a script without a lexicon
        _warned = True
        print(f"masry-voice: no pronunciation lexicon at {DEFAULT}; "
              f"words in lexicon/eg.tsv will be read the model's way", file=sys.stderr)
    return table


def _matcher(table: dict[str, str]):
    compiled = getattr(table, "_re", None)
    if compiled is not None:
        return compiled
    if not table:
        return None
    keys = sorted({bare(k) for k in table}, key=len, reverse=True)   # «ميتة» before «ميت»
    body = "|".join(_GAP.join(re.escape(ch) for ch in k) for k in keys)
    # the marks that trail the last letter belong to the word: leaving them behind would put a
    # stray vowel on the spoken spelling
    pattern = re.compile(_BOUND_L + "(" + body + ")" + _GAP + _BOUND_R)
    if isinstance(table, Table):
        table._re = pattern
    return pattern


def apply(text: str, table: dict[str, str] | None = None) -> str:
    """Every whole-word key in `text` replaced by its spoken spelling."""
    if not text or not table:
        return text
    pattern = _matcher(table)
    if pattern is None:
        return text
    index = getattr(table, "_index", None)
    if index is None:
        index = {bare(k): v for k, v in table.items()}
        if isinstance(table, Table):
            table._index = index
    return pattern.sub(lambda m: index.get(bare(m.group(1)), m.group(1)), text)
