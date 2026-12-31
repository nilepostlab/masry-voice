"""Script format and the numeral-cut rule.

A script is plain text. Three kinds of line:

    #speaker: narrator        <- switches the voice for the lines that follow
    [amb: village_night 0.25] <- an ambience bed, level 0..1, starts here, runs to the end
    [sfx: door_slam]          <- a one-shot effect at this point in the timeline
    [pause: 1.5]              <- hold a beat, in seconds; a bare [pause] holds the scene pause

A cue line that does not parse is skipped and reported in `Script.warnings`, not read
aloud: a typo in a cue should not end up in the episode.
    الحكاية بدأت سنة ١٩٣١...   <- narration for the current speaker

Anything after `#` at the start of a word is a comment line only if it starts the line
with `# ` (hash space); `#speaker:` is a directive.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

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
MAX_PAUSE_S = 60.0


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
            level = float(m.group(2) or 0.3)
            if not 0.0 <= level <= 1.0:
                s.warnings.append(f"line {number}: [amb: {m.group(1)} {level}] level is outside 0..1")
            s.cues.append(Cue("amb", name=m.group(1), level=level))
            continue
        m = re.match(r"^\[sfx:\s*([\w\-]+)(?:\s+([\d.]+))?\]$", low)
        if m:
            level = float(m.group(2) or 0.7)
            if not 0.0 <= level <= 1.0:
                s.warnings.append(f"line {number}: [sfx: {m.group(1)} {level}] level is outside 0..1")
            s.cues.append(Cue("sfx", name=m.group(1), level=level))
            continue
        m = re.match(r"^\[pause(?:\s*:\s*([\d.]+))?\]$", low)
        if m:
            seconds = float(m.group(1)) if m.group(1) else None
            if seconds is not None and seconds > MAX_PAUSE_S:
                s.warnings.append(f"line {number}: [pause: {m.group(1)}] is longer than "
                                  f"{MAX_PAUSE_S:g} s; held for {MAX_PAUSE_S:g} s instead")
                seconds = MAX_PAUSE_S
            s.cues.append(Cue("pause", seconds=seconds))
            continue
        if low.startswith("["):
            # a cue line that does not parse is a typo, and reading it aloud is worse than dropping it
            s.warnings.append(f"line {number}: {low!r} is not a cue this format knows; skipped")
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
