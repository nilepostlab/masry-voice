"""A pronunciation lexicon for words the model gets wrong.

The front end reads the marks on a word, so the cheapest fix is to change the spelling we
hand it: «ميت» is read "meet", «مَيِّت» is read "mayyit"-ish. One line per problem word in
lexicon/eg.tsv, no model change, no retraining.
"""
from __future__ import annotations
import os
import re
import sys

from . import paths

DEFAULT = str(paths.find("lexicon", "eg.tsv") or paths.CHECKOUT / "lexicon" / "eg.tsv")
_warned = False


def load(path: str | None = None) -> dict[str, str]:
    global _warned
    path = path or DEFAULT
    table: dict[str, str] = {}
    if not path or not os.path.exists(path):
        # a missing default file means every pronunciation fix is silently gone, which is worth
        # one line on stderr: it is a broken install, not a script without a lexicon
        if path == DEFAULT and not _warned:
            _warned = True
            print(f"masry-voice: no pronunciation lexicon at {DEFAULT}; "
                  f"words in lexicon/eg.tsv will be read the model's way", file=sys.stderr)
        return table
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].strip():
            table[parts[0].strip()] = parts[1].strip()
    return table


def apply(text: str, table: dict[str, str] | None = None) -> str:
    if not table:
        return text
    for written, spoken in table.items():
        # whole word only: Arabic letters on both sides must not match
        text = re.sub(r"(?<![\u0621-\u064A])" + re.escape(written) + r"(?![\u0621-\u064A])",
                      spoken, text)
    return text
