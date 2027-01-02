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

The show's own words sit above all of them: `lexicon/owned/*.tsv` holds the words that came out of
Youssef's episode scripts and out of nothing else, so no other licence reaches them. That layer is
read after the stack above, which makes it win over the base dictionary and over
`lexicon/imported/`; a dialect layer asked for on the command line still wins over it, because a run
that asked for a dialect asked for exactly that.

One more file sits outside the stack: `lexicon/eg-pron.unverified.tsv` holds candidate readings
that no reference has confirmed. It is never merged silently. Pass `include_unverified=True` to
`load()` when a run should use the candidates too.

A fourth file is always read, at the lowest precedence of all: `lexicon/eg-pron.plain.tsv`. Its
lines are the word and nothing else — no marks — because the reference's reading of that word
cannot be written without a mark the written form does not support (a final ا that stands for a
short vowel, for example). Those words are recorded, not vocalised: the engine reads them from
plain text the way it reads any other word, which is closer than a mark we know is wrong. A
diacritised line always wins over a plain one.
"""
from __future__ import annotations
import os
import re
import sys
import warnings

from . import paths

# highest precedence first
LAYERS = ("eg.tsv", "tashkeel-eg.tsv", "eg-pron.tsv")
OWNED = "owned"
IMPORTED = "imported"
UNVERIFIED = "eg-pron.unverified.tsv"
PLAIN = "eg-pron.plain.tsv"
DIALECTS = "dialects"
ENGLISH = "en-pron.tsv"
ENGLISH_HAND = "en-extra.tsv"
ENGLISH_BRIDGE = "en-bridge.tsv"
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

# The English layer is matched with a Latin boundary of its own, or «test» would be found inside
# «testing» and inside «tests». A word written with both scripts (an Arabic suffix on an English
# stem) is matched on its Latin part only when the Arabic letters around it are not Arabic keys
# themselves, which the two passes settle without a rule.
LATIN = "A-Za-z"
_LATIN_RE = re.compile("[" + LATIN + "]")
_BOUND_L_LATIN = r"(?<![" + LATIN + r"])"
_BOUND_R_LATIN = r"(?![" + LATIN + r"])"

# The marks sit between the letters of a word, so a bare key never lines up with a vocalised
# word in the text. `apply` searches the bare form of the text and carries the hit back to the
# spans it came from; these are the marks it has to step over.
MARKS = "\u064B-\u0652\u0653-\u0655\u0656-\u065F\u0670\u0640"
_MARK_RE = re.compile("[" + MARKS + "]")
_MARKS = (frozenset(chr(c) for c in range(0x064B, 0x0656))
          | frozenset(chr(c) for c in range(0x0656, 0x0660))
          | {"\u0670", "\u0640"})
_TRAILING = re.compile("[" + MARKS + "]+")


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
    # a Table, not a plain dict: the compiled matcher and the bare-key index hang off it, and
    # `load(path)` (what --lexicon passes) used to hand back a plain dict, so both were rebuilt
    # on every line of a render instead of once
    table: dict[str, str] = Table()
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


def dialect_path(name: str) -> str:
    """The file for one dialect layer, and a sentence naming the ones that exist."""
    found = paths.find("lexicon", DIALECTS, f"{name}.tsv")
    if found is None:
        here = paths.find("lexicon", DIALECTS)
        known = sorted(p.stem for p in here.glob("*.tsv")) if here else []
        raise SystemExit(f"masry-voice: no dialect layer {name!r}. "
                         f"The layers here are: {', '.join(known) or 'none'}")
    return str(found)


def missing_layers(base: str, include_unverified: bool = False) -> list[str]:
    """The layers this loader reads that are not where it expects them.

    A wheel that shipped the layers flat instead of in their own directories dropped
    `imported/` and `owned/` without a word: the table came out 13,879 entries short and every
    reading in those layers was silently off. Naming what is missing is the difference between
    a quiet wrong answer and a message someone can act on.
    """
    wanted = [*LAYERS, ENGLISH_HAND, ENGLISH, ENGLISH_BRIDGE, PLAIN]
    if include_unverified:
        wanted.append(UNVERIFIED)
    paths_to_check = [os.path.join(base, name) for name in wanted]
    paths_to_check += [os.path.join(base, IMPORTED), os.path.join(base, OWNED)]
    return [os.path.relpath(p, base) for p in paths_to_check if not os.path.exists(p)]


def load(path: str | None = None, include_unverified: bool = False,
         dialect: str | None = None) -> dict[str, str]:
    """The merged lexicon, or one file when `path` names it.

    `include_unverified` adds lexicon/eg-pron.unverified.tsv, whose entries no reference has
    confirmed. It is off by default so a run never picks up an unchecked reading by accident.

    `dialect` stacks `lexicon/dialects/<name>.tsv` on top of the merged layers. A dialect file
    holds only the words whose reading differs from Cairene, so it has to win over the base, and
    the run that asked for it asked for exactly that. `cairo` is the base and changes nothing.
    Every dialect layer is a draft: read its own header before rendering an episode in it.
    """
    global _warned
    if path:
        return _read(path)
    base = os.path.dirname(DEFAULT)          # a checkout and a wheel both keep the layers together
    gone = missing_layers(base, include_unverified)
    if gone:
        warnings.warn(
            f"masry-voice: the lexicon at {base} is missing {', '.join(gone)}; the words in "
            f"those layers fall back to the engine's own reading. An install that drops a "
            f"layer is broken, not a script without a lexicon.",
            RuntimeWarning, stacklevel=2)
    table = Table()
    # Words that came from someone else's corpus live in lexicon/imported/, one file per source,
    # each under that source's licence. They are read first so a reading written here always wins.
    imported = os.path.join(base, IMPORTED)
    if os.path.isdir(imported):
        for name in sorted(os.listdir(imported)):
            if name.endswith(".tsv"):
                table.update(_read(os.path.join(imported, name)))
    for name in reversed(LAYERS):            # lowest precedence first, so eg.tsv lands last
        table.update(_read(os.path.join(base, name)))
    # the words that came out of the show's own scripts: ours, and above everything borrowed
    owned = os.path.join(base, OWNED)
    if os.path.isdir(owned):
        for name in sorted(os.listdir(owned)):
            if name.endswith(".tsv"):
                table.update(_read(os.path.join(owned, name)))
    if dialect:
        table.update(_read(dialect_path(dialect)))   # the requested dialect outranks the base
    # English keys cannot collide with Arabic ones, so this only adds: a word the show says in
    # English gets an Arabic spelling the engine can read. A file written by hand in eg.tsv still
    # wins, because it was merged first and update() would overwrite it -- so this layer is read
    # with setdefault, and a measured reading always keeps the word.
    # the hand-written English words first, so the generated file cannot overrule one
    for name in (ENGLISH_HAND, ENGLISH, ENGLISH_BRIDGE):
        for key, value in _read(os.path.join(base, name)).items():
            table.setdefault(key, value)
    if include_unverified:                   # lowest precedence of all: a confirmed line wins
        for key, value in _read(os.path.join(base, UNVERIFIED)).items():
            table.setdefault(key, value)
    for key, value in _read(os.path.join(base, PLAIN)).items():
        table.setdefault(key, value)         # a word left to the engine; never overrules a reading
    if not table and not _warned:
        # every pronunciation fix silently gone is a broken install, not a script without a lexicon
        _warned = True
        print(f"masry-voice: no pronunciation lexicon at {DEFAULT}; "
              f"words in lexicon/eg.tsv will be read the model's way", file=sys.stderr)
    return table


def _matcher(table: dict[str, str], left: str = _BOUND_L, right: str = _BOUND_R,
             fold: bool = False):
    """One compiled alternation for the table, longest key first, built once per table."""
    compiled = getattr(table, "_re", None)
    if compiled is not None:
        return compiled
    if not table:
        return None
    keys = sorted({bare(k) for k in table if bare(k)}, key=len, reverse=True)  # «ميتة» before «ميت»
    if not keys:
        return None
    pattern = re.compile(left + "(" + "|".join(re.escape(k) for k in keys) + ")" + right,
                         re.IGNORECASE if fold else 0)
    if isinstance(table, Table):
        table._re = pattern
    return pattern


def _index(table: dict[str, str]) -> dict[str, str]:
    """The table keyed by its bare form: the form a match comes back in."""
    index = getattr(table, "_index", None)
    if index is None:
        index = {bare(k): v for k, v in table.items() if bare(k)}
        if isinstance(table, Table):
            table._index = index
    return index


def _split(table: dict[str, str]):
    """The table cut in two: Arabic keys and Latin keys, each matched with its own boundary."""
    parts = getattr(table, "_split", None)
    if parts is None:
        arabic, latin = Table(), Table()
        for key, value in table.items():
            (latin if _LATIN_RE.search(key) else arabic)[key] = value
        parts = (arabic, latin)
        if isinstance(table, Table):
            table._split = parts
    return parts


def _bare_with_spans(text: str) -> tuple[str, list[int]]:
    """The text with its marks removed, and where each remaining character came from."""
    chars, spans = [], []
    for i, ch in enumerate(text):
        if ch not in _MARKS:
            chars.append(ch)
            spans.append(i)
    return "".join(chars), spans


def apply(text: str, table: dict[str, str] | None = None) -> str:
    """Every whole-word key in `text` replaced by its spoken spelling.

    The marks sit between the letters of a word, so a key is matched against the bare form of the
    text and the hit is carried back to the spans it came from. Putting the marks into the pattern
    itself (`letter[marks]*letter…`) matched the same words but cost 1.7 s of regex compile per
    process, and a one-line `say` paid it in full.
    """
    if not text or not table:
        return text
    arabic, latin = _split(table)
    text = _apply_one(text, arabic, _BOUND_L, _BOUND_R)
    if latin and _LATIN_RE.search(text):
        text = _apply_one(text, latin, _BOUND_L_LATIN, _BOUND_R_LATIN, fold=True)
    return text


def _apply_one(text: str, table: dict[str, str], left: str, right: str,
               fold: bool = False) -> str:
    """One pass of the replacement over one half of the table.

    `fold` is for the English half: a script writes «Higgs» as often as «higgs», and the layer is
    keyed in lower case. The exact spelling is tried first, so a layer written by hand with a
    capital in it still wins over the folded one.
    """
    pattern = _matcher(table, left, right, fold)
    if pattern is None:
        return text
    index = _index(table)
    bared, spans = _bare_with_spans(text)
    out: list[str] = []
    last = 0
    for m in pattern.finditer(bared):
        start, end = spans[m.start()], spans[m.end() - 1] + 1
        trail = _TRAILING.match(text, end)       # the marks after the last letter are the word's
        if trail:
            end = trail.end()
        if start < last:                         # inside a replacement already made
            continue
        spoken = index.get(m.group(1))
        if spoken is None and fold:
            spoken = index.get(m.group(1).lower())
        if spoken is None:
            continue
        out.append(text[last:start])
        out.append(spoken)
        last = end
    out.append(text[last:])
    return "".join(out)
