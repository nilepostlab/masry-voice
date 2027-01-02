#!/usr/bin/env python3
"""Rewrite the hard words of a text with hand diacritics.

    python scripts/apply_lexicon.py lexicon/tashkeel-eg.tsv in.txt out.txt [--numbers]

Whole words only, punctuation kept, and the same word is replaced wherever it appears. A line
that does not change the text is a line that was never needed.

`--numbers` writes the digits out as words first, with the same front end the renderer uses
(`masry_voice.text.normalize`). It used to call a second copy of the number speller in
`scripts/ar_numbers.py`, which had drifted from the renderer's: 289 of the first 1,007 numbers
came out spelled differently, and any number of a million or more raised KeyError. An audit that
builds its expected text with a different speller from the renderer's reports errors that are its
own.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


def load(path: str) -> dict:
    table = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) == 2 and parts[0].strip():
            table[parts[0].strip()] = parts[1].strip()
    return table


def apply(text: str, table: dict) -> str:
    hits = {w: 0 for w in table}
    out = []
    for token in re.split(r"(\W+)", text):
        bare = re.sub(r"[^\u0600-\u06FF]", "", token)
        if bare in table:
            out.append(table[bare])
            hits[bare] += 1
        else:
            out.append(token)
    # the token split leaves a combining shadda behind (it is \W in Python), so a word the text
    # already wrote as هتعدّ comes back as هَتَعِدّّ; one shadda is the word, two are a typo
    out_text = re.sub("\u0651{2,}", "\u0651", "".join(out))
    out = [out_text]
    used = {w: n for w, n in hits.items() if n}
    print(f"replaced {sum(used.values())} words from {len(used)} lexicon entries", file=sys.stderr)
    return "".join(out)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit("usage: apply_lexicon.py <lexicon.tsv> <in.txt> <out.txt> [--numbers]")
    table = load(sys.argv[1])
    text = Path(sys.argv[2]).read_text(encoding="utf-8")
    if "--numbers" in sys.argv:                      # same digit-to-words pass the renderer does
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
        from masry_voice.text import normalize
        text = normalize(text)
    result = apply(text, table)
    Path(sys.argv[3]).write_text(result, encoding="utf-8")
    print(result[:300])
