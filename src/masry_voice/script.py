"""Script format and the numeral-cut rule.

A script is plain text. Three kinds of line:

    #speaker: narrator        <- switches the voice for the lines that follow
    [amb: village_night 0.25] <- an ambience bed, level 0..1, starts here, runs to the end
    [sfx: door_slam]          <- a one-shot effect at this point in the timeline; level 0..1, and
                                 the default SFX_LEVEL is the level mix.SFX_GAIN is calibrated at
    [pause: 1.5]              <- hold a beat, in seconds; a bare [pause] holds the scene pause

A cue line that does not parse is skipped and reported in `Script.warnings`, not read
aloud: a typo in a cue should not end up in the episode.
    الحكاية بدأت سنة ١٩٣١...   <- narration for the current speaker
    c01 | الراوي (٣٥ سنة) | ... <- a block: the id and the parenthetical are never read aloud

Anything after `#` at the start of a word is a comment line only if it starts the line
with `# ` (hash space); `#speaker:` is a directive.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

from .mix import SFX_LEVEL_REF

# A numeral is cut out and read on its own. The trailing percent sign and a leading minus
# belong to the numeral: cut them off and normalize() never sees the pair, so «٥٠٪» loses
# «في المية» and «-٥» loses «سالب».
NUM = re.compile(r"([-\u2212]?(?:\d[\d.,:/٪%-]*\d(?:\s*[٪%])?|\d(?:\s*[٪%])?))")

# Letters that lean on the next word: «و١٨» is one word, «سنة١٩٣١» is two.
PROCLITIC = frozenset({"و", "ب", "ل", "ف", "ك", "ال", "وال", "بال", "لل", "فال", "كال",
                       "ولل", "أل", "ول"})


# A pause is a beat, not a hold: `[pause: 150]` is a typo for 1.5, and taken literally it is 150 s
# of zeros allocated up front (an hour-long pause is 350 MB, a day is 8 GB). Anything past this is
# clamped and reported, the same way an out-of-range level is.
# The block form the studio writes: a block id, the character with a parenthetical note, the text.
#     c01 | الراوي (٣٥ سنة، هادي) | أول سطر من الحكاية.
# Neither the id nor the parenthetical is speech: reading "c01" and "35 years old" aloud is what
# this pattern exists to prevent.
BLOCK = re.compile(r"^(c\d+)\s*\|\s*([^|]+?)\s*\|\s*(.+)$", re.IGNORECASE)
NOTE = re.compile(r"\s*\([^)]*\)\s*$")

MAX_PAUSE_S = 60.0

# The level a bare `[sfx: name]` carries. mix.SFX_GAIN is the gain at this level, so a script that
# names no level mixes exactly as it did before the level was read at all.
SFX_LEVEL = SFX_LEVEL_REF
AMB_LEVEL = 0.3


@dataclass
class Cue:
    kind: str            # "line" | "amb" | "sfx"
    speaker: str = "narrator"
    text: str = ""
    name: str = ""        # asset name for amb/sfx
    level: float = 0.3
    seconds: float | None = None   # a pause, in seconds; None means the scene pause


@dataclass
class Script:
    cues: list[Cue] = field(default_factory=list)
    title: str = ""
    warnings: list[str] = field(default_factory=list)   # what the parser tolerated, and where


def read(path: str) -> str:
    """A script file as text.

    utf-8-sig, not utf-8: a script saved by Notepad or Word starts with a byte-order mark, and read
    as utf-8 that mark is the first character of the first line. `#speaker: elder` on line 1 then
    stops being a directive — it becomes narration, so the directive is read aloud and every line
    below it keeps the previous voice. The BOM is a file marker, not text.
    """
    with open(path, encoding="utf-8-sig") as fh:
        return fh.read()


def _value(raw: str) -> float | None:
    r"""The number a cue carries, or None when the digits are not a number after all.

    The pattern that finds a value (`[\d.]+`) accepts «1.2.3» and «..», and float() then raised
    ValueError from inside parse(): one typo in a cue line ended the whole render with a traceback
    instead of the warning this format promises.
    """
    try:
        return float(raw)
    except ValueError:
        return None


def _level(raw: str | None, default: float, kind: str, name: str, number: int,
           warnings: list[str]) -> float | None:
    """A cue's level, clamped to 0..1, or None when the value is not a number (the cue is skipped)."""
    if raw is None:
        return default
    level = _value(raw)
    if level is None:
        warnings.append(f"line {number}: [{kind}: {name} {raw}] is not a number; cue skipped")
        return None
    if not 0.0 <= level <= 1.0:
        clamped = min(1.0, max(0.0, level))
        warnings.append(f"line {number}: [{kind}: {name} {raw}] level is outside 0..1; "
                        f"clamped to {clamped:g}")
        level = clamped
    return level


def parse(text: str, title: str = "") -> Script:
    s = Script(title=title)
    speaker = "narrator"
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        if not line.strip():
            continue
        low = line.strip()
        if low.startswith("#speaker:"):
            speaker = low.split(":", 1)[1].strip()
            if not speaker:
                s.warnings.append(f"line {number}: «#speaker:» has no name, staying on {speaker or 'narrator'}")
                speaker = "narrator"
            continue
        if low.startswith("#"):
            if low.split(":", 1)[0].strip().lower().startswith("#speaker"):
                s.warnings.append(f"line {number}: {low!r} looks like a speaker change but has no colon; "
                                  f"treated as a comment")
            continue
        m = re.match(r"^\[amb:\s*([\w\-]+)(?:\s+([\d.]+))?\]$", low)
        if m:
            level = _level(m.group(2), AMB_LEVEL, "amb", m.group(1), number, s.warnings)
            if level is not None:
                s.cues.append(Cue("amb", name=m.group(1), level=level))
            continue
        m = re.match(r"^\[sfx:\s*([\w\-]+)(?:\s+([\d.]+))?\]$", low)
        if m:
            level = _level(m.group(2), SFX_LEVEL, "sfx", m.group(1), number, s.warnings)
            if level is not None:
                s.cues.append(Cue("sfx", name=m.group(1), level=level))
            continue
        m = re.match(r"^\[pause(?:\s*:\s*([\d.]+))?\]$", low)
        if m:
            if m.group(1) is None:
                s.cues.append(Cue("pause", seconds=None))
                continue
            seconds = _value(m.group(1))
            if seconds is None:
                s.warnings.append(f"line {number}: [pause: {m.group(1)}] is not a number; "
                                  f"cue skipped")
                continue
            if seconds > MAX_PAUSE_S:
                s.warnings.append(f"line {number}: [pause: {m.group(1)}] is longer than "
                                  f"{MAX_PAUSE_S:g} s; held for {MAX_PAUSE_S:g} s instead")
                seconds = MAX_PAUSE_S
            s.cues.append(Cue("pause", seconds=seconds))
            continue
        if low.startswith("["):
            # a cue line that does not parse is a typo, and reading it aloud is worse than dropping it
            s.warnings.append(f"line {number}: {low!r} is not a cue this format knows; skipped")
            continue
        if re.match(r"^c\d+\s*\|", low, re.IGNORECASE) and not BLOCK.match(low):
            s.warnings.append(f"line {number}: {low!r} looks like a block but has no text; skipped")
            continue
        m = BLOCK.match(low)
        if m:
            block, who, spoken = m.group(1), m.group(2).strip(), m.group(3).strip()
            name = NOTE.sub("", who).strip() or speaker
            if not spoken:
                s.warnings.append(f"line {number}: block {block} has no text; skipped")
                continue
            s.cues.append(Cue("line", speaker=name, text=spoken))
            continue
        s.cues.append(Cue("line", speaker=speaker, text=low))
    return s


def split_at_numbers(text: str) -> list[str]:
    """Cut a line at every numeral so each number can be read as its own utterance.

    This is the rule chosen by ear on 31 Dec 2026: a number inside a running
    sentence gets welded into its neighbours by small models; on its own it is read
    correctly. Numbers are rejoined with a 30 ms crossfade and no silence.
    """
    pieces, last = [], 0
    for m in NUM.finditer(text):
        before = text[last:m.start()]
        token = m.group(0)
        # «و١٨» is one word: a single-letter proclitic stays on the number instead of
        # becoming a one-letter utterance of its own.
        glued = re.search(r"([\u0621-\u064A\u0640]+)$", before)
        if glued and glued.group(1).replace("\u0640", "") in PROCLITIC:
            token = glued.group(1) + token
            before = before[:glued.start()]
        if before.strip():
            pieces.append(before)
        pieces.append(token)
        last = m.end()
    tail = text[last:]
    if tail.strip():
        pieces.append(tail)
    # a piece that is only punctuation has nothing to pronounce. \w covers Arabic letters and
    # digits; Arabic punctuation (؟ ، ؛ ٪) is not \w and is dropped with it.
    return [p for p in pieces if re.search(r"\w", p)]
