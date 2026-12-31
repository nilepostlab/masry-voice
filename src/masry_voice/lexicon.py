"""A pronunciation lexicon for words the model gets wrong.

The front end reads the marks on a word, so the cheapest fix is to change the spelling we
hand it: «ميت» is read "meet", «مَيِّت» is read "mayyit"-ish. One line per problem word in
lexicon/eg.tsv, no model change, no retraining.
"""
from __future__ import annotations
import os
import re

DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "lexicon", "eg.tsv")


def load(path: str | None = None) -> dict[str, str]:
    path = path or DEFAULT
    table: dict[str, str] = {}
    if not path or not os.path.exists(path):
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
