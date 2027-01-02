#!/usr/bin/env python3
"""How much of a script the Egyptian dictionary covers, and what to write next.

    python3 scripts/build_eg_lexicon.py out/seg.txt
    python3 scripts/build_eg_lexicon.py out/*.txt --top 40 --out /tmp/next-words.tsv

The episode text is passed in, never stored here: the show's scripts are not in this repository.
The report is the loop that makes the dictionary grow — render an episode, run this on its text,
and the uncovered words come back ranked by how often the episode says them.
"""
from __future__ import annotations
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from masry_voice import lexicon, paths        # noqa: E402

DIACRITICS = "\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670\u0653\u0654\u0655\u0640"
WORD = re.compile(r"[\u0621-\u064A]+")


def words(path: str) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    return WORD.findall(text.translate({ord(c): None for c in DIACRITICS}))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("text", nargs="+", help="script text files (the episode's own text)")
    ap.add_argument("--lexicon", default="", help="one lexicon file instead of the merged layers")
    ap.add_argument("--top", type=int, default=25, help="how many uncovered words to list")
    ap.add_argument("--out", default="", help="write the uncovered words here as a TSV to fill in")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    table = lexicon.load(args.lexicon or None)
    counts: collections.Counter[str] = collections.Counter()
    for path in args.text:
        counts.update(words(path))

    total = sum(counts.values())
    unique = len(counts)
    covered = sum(n for w, n in counts.items() if w in table)
    uncovered = [(w, n) for w, n in counts.most_common() if w not in table]

    # which layer each covered word came from, so a thin Egyptian layer is visible as a number
    layers = {}
    for name in lexicon.LAYERS:
        found = paths.find("lexicon", name)
        layers[name] = len(lexicon._read(str(found))) if found else 0

    report = {
        "tokens": total,
        "unique": unique,
        "covered_tokens": covered,
        "coverage": round(covered / total, 4) if total else 0.0,
        "covered_unique": unique - len(uncovered),
        "uncovered": [{"word": w, "count": n} for w, n in uncovered[:args.top]],
        "entries": len(table),
        "layers": layers,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("# written<TAB>spoken<TAB>alternative -- fill the middle column, Egyptian not Fusha\n")
            for w, n in uncovered:
                fh.write(f"{w}\t\t# {n}\n")
        report["out"] = args.out

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"{total} words, {unique} different; the dictionary covers {covered} of them "
              f"({report['coverage']:.1%}) and {report['covered_unique']}/{unique} different words")
        print(f"{report['entries']} entries: " + ", ".join(f"{k} {v}" for k, v in layers.items()))
        if uncovered:
            print(f"next {min(args.top, len(uncovered))} to write:")
            for w, n in uncovered[:args.top]:
                print(f"  {n:5d}  {w}")
        if args.out:
            print(f"wrote {len(uncovered)} uncovered words to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
