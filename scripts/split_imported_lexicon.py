#!/usr/bin/env python3
"""Split the dictionary by where its words came from.

    python3 scripts/split_imported_lexicon.py --amiya egy_amiya.parquet \
        --fr3on fr3on_train.parquet fr3on_test.parquet --tatoeba arz_sentences.tsv

The repository cannot point at a per-word provenance record, because none was kept: the harvest
took single words out of open corpora and wrote them into eg-pron.tsv beside words written here.
What can be done is the conservative thing — a word that exists in one of those corpora is treated
as coming from it, because claiming a word we cannot prove is ours is the risk worth avoiding.

A word found in more than one source goes to the narrowest licence: CC BY 4.0 before CC BY 2.0
before Apache-2.0. Each output file carries its source, the licence and what this repository
changed (the vowel marks, which are ours).

Only single words are written. Nothing the script reads is stored: it stores a word and a reading,
which is what the dictionary already held.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

DIACRITICS = "\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670\u0653\u0654\u0655\u0640"
WORD = re.compile(r"[\u0621-\u064A]+")
ROOT = pathlib.Path(__file__).resolve().parent.parent
LEXICON = ROOT / "lexicon"
IMPORTED = LEXICON / "imported"

SOURCES = {
    "fr3on": dict(
        licence="CC BY 4.0", url="https://creativecommons.org/licenses/by/4.0/",
        dataset="https://huggingface.co/datasets/fr3on/egyptian-dialogue",
        title="fr3on/egyptian-dialogue", rank=0),
    "tatoeba": dict(
        licence="CC BY 2.0", url="https://creativecommons.org/licenses/by/2.0/",
        dataset="https://tatoeba.org", title="Tatoeba, Egyptian Arabic sentences", rank=1),
    "egy-amiya": dict(
        licence="Apache License 2.0", url="https://www.apache.org/licenses/LICENSE-2.0",
        dataset="https://huggingface.co/datasets/RanaGaber/Egy_AMIYA",
        title="RanaGaber/Egy_AMIYA", rank=2),
}


def words_in(text: str) -> set[str]:
    return set(WORD.findall(str(text).translate({ord(c): None for c in DIACRITICS})))


def words_in_parquet(path: str) -> set[str]:
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    out: set[str] = set()
    for column in table.column_names:
        values = table[column].to_pylist()
        if values and isinstance(values[0], str):
            for value in values:
                out |= words_in(value)
    return out


def words_in_tsv(path: str) -> set[str]:
    out: set[str] = set()
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        for part in parts[1:]:
            out |= words_in(part)
    return out


def read_dictionary():
    entries = []
    for line in (LEXICON / "eg-pron.tsv").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        entries.append(line)
    return entries


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--amiya", nargs="*", default=[])
    ap.add_argument("--fr3on", nargs="*", default=[])
    ap.add_argument("--tatoeba", nargs="*", default=[])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    source_words = {
        "amiya": set().union(*(words_in_parquet(p) for p in args.amiya)) if args.amiya else set(),
        "fr3on": set().union(*(words_in_parquet(p) for p in args.fr3on)) if args.fr3on else set(),
        "tatoeba": set().union(*(words_in_tsv(p) for p in args.tatoeba)) if args.tatoeba else set(),
    }
    key = {"amiya": "egy-amiya"}
    owner: dict[str, str] = {}
    for name, words in sorted(source_words.items(), key=lambda kv: SOURCES[key.get(kv[0], kv[0])]["rank"]):
        for word in words:
            owner.setdefault(word, key.get(name, name))

    entries = read_dictionary()
    kept, moved = [], {name: [] for name in SOURCES}
    for line in entries:
        word = line.split("\t")[0].strip()
        source = owner.get(word)
        if source:
            moved[source].append(line)
        else:
            kept.append(line)

    print(f"dictionary entries: {len(entries)}")
    for name in SOURCES:
        print(f"  {name:10} {len(moved[name]):6} entries")
    print(f"  ours       {len(kept):6} entries")
    if args.dry_run:
        return 0

    IMPORTED.mkdir(parents=True, exist_ok=True)
    for name, meta in SOURCES.items():
        header = (
            f"# {meta['title']} — single words, {meta['licence']}\n"
            f"#\n"
            f"# Source: {meta['dataset']}\n"
            f"# Licence: {meta['licence']} — {meta['url']}\n"
            f"#\n"
            f"# This file is NOT under the repository's masry-voice licence. The words came from the\n"
            f"# source above and stay under its licence. What this repository added is the reading:\n"
            f"# the vowel marks and the spoken form in column two were written here, from the show's\n"
            f"# own audio, and are not part of the source. No sentence, tweet, transcript or dialogue\n"
            f"# from the source is stored — a word and its reading, nothing else.\n"
            f"#\n"
            f"# written<TAB>spoken\n"
        )
        body = "\n".join(sorted(moved[name]))
        (IMPORTED / f"{name}.tsv").write_text(header + (body + "\n" if body else ""), encoding="utf-8")

    original = (LEXICON / "eg-pron.tsv").read_text(encoding="utf-8")
    header = "".join(line + "\n" for line in original.splitlines() if line.lstrip().startswith("#"))
    (LEXICON / "eg-pron.tsv").write_text(header + "\n".join(kept) + "\n", encoding="utf-8")
    print("written: lexicon/imported/*.tsv and the reduced eg-pron.tsv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
