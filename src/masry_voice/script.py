"""Script format and the numeral-cut rule.

A script is plain text. Three kinds of line:

    #speaker: narrator        <- switches the voice for the lines that follow
    [amb: village_night 0.25] <- an ambience bed, level 0..1, starts here, runs to the end
    [sfx: door_slam]          <- a one-shot effect at this point in the timeline
    [pause: 1.5]              <- hold a beat, in seconds; a bare [pause] holds the scene pause
    الحكاية بدأت سنة ١٩٣١...   <- narration for the current speaker

Anything after `#` at the start of a word is a comment line only if it starts the line
with `# ` (hash space); `#speaker:` is a directive.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

# A numeral is cut out and read on its own. The trailing percent sign belongs to the
# numeral: cut it off and normalize() never sees the pair, so «٥٠٪» loses «في المية».
NUM = re.compile(r"(\d[\d.,:/٪%-]*\d(?:\s*[٪%])?|\d(?:\s*[٪%])?)")


@dataclass
class Cue:
    kind: str            # "line" | "amb" | "sfx"
    speaker: str = "narrator"
    text: str = ""
    name: str = ""       # asset name for amb/sfx
    level: float = 0.3
    seconds: float = 0.0  # a pause, in seconds; 0 means the scene pause


@dataclass
class Script:
    cues: list[Cue] = field(default_factory=list)
    title: str = ""


def parse(text: str, title: str = "") -> Script:
    s = Script(title=title)
    speaker = "narrator"
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        low = line.strip()
        if low.startswith("#speaker:"):
            speaker = low.split(":", 1)[1].strip() or "narrator"
            continue
        if low.startswith("#") and not low.startswith("#speaker:"):
            continue
        m = re.match(r"^\[amb:\s*([\w\-]+)(?:\s+([\d.]+))?\]$", low)
        if m:
            s.cues.append(Cue("amb", name=m.group(1), level=float(m.group(2) or 0.3)))
            continue
        m = re.match(r"^\[sfx:\s*([\w\-]+)(?:\s+([\d.]+))?\]$", low)
        if m:
            s.cues.append(Cue("sfx", name=m.group(1), level=float(m.group(2) or 0.7)))
            continue
        m = re.match(r"^\[pause(?:\s*:\s*([\d.]+))?\]$", low)
        if m:
            s.cues.append(Cue("pause", seconds=float(m.group(1) or 0.0)))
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
        glued = re.search(r"([\u0621-\u064A]+)$", before)
        if glued and len(glued.group(1)) == 1:
            token = glued.group(1) + token
            before = before[:glued.start()]
        if before.strip():
            pieces.append(before)
        pieces.append(token)
        last = m.end()
    tail = text[last:]
    if tail.strip():
        pieces.append(tail)
    # a piece that is only punctuation has nothing to pronounce
    return [p for p in pieces if re.search(r"[\w\u0600-\u06FF]", p)]
