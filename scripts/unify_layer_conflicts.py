#!/usr/bin/env python3
"""One reading per word: drop the lines a higher layer already overrules.

    python3 scripts/unify_layer_conflicts.py --dry-run
    python3 scripts/unify_layer_conflicts.py

The layers disagree in a handful of places, and because `lexicon.load()` merges them in a fixed
order the disagreement is invisible at render time: the higher layer wins and the loser is dead
weight that reads like a second opinion. This script finds the words whose reading differs between
layers and removes the losing line from the layer that loses, so the file says what the renderer
does.

The order, and therefore who wins, is the one in `masry_voice.lexicon`:

    eg.tsv (measured on the show's own text)      wins
    tashkeel-eg.tsv (fixed real renders)          next
    eg-pron.tsv (the dictionary)                  next
    lexicon/imported/*.tsv (someone else's words) last

`lexicon/lahga-arz.tsv` is not edited: it is a third-party file under CC BY-SA 4.0 and it is kept
as it was received. It loses at load time, which is where the conflict is resolved.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LEXICON = ROOT / "lexicon"
# highest precedence first
STACK = ("eg.tsv", "tashkeel-eg.tsv", "eg-pron.tsv")


def stack_files():
    """The layers in precedence order, with the imported files last: they are read first."""
    for name in STACK:
        yield LEXICON / name
    for path in sorted((LEXICON / "imported").glob("*.tsv")):
        yield path


def lines_of(path: pathlib.Path):
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        yield number, line


def entries(path: pathlib.Path):
    for _, line in lines_of(path):
        if line.strip() and not line.lstrip().startswith("#"):
            parts = line.split("\t")
            if len(parts) >= 2:
                yield parts[0].strip(), parts[1].strip(), line


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    files = list(stack_files())
    winner: dict[str, tuple[str, str]] = {}
    for path in files:
        for word, spoken, _ in entries(path):
            winner.setdefault(word, (spoken, path.name))

    removed_total = 0
    for path in reversed(files):                     # lowest precedence first
        name = path.name
        kept, removed = [], []
        for number, line in lines_of(path):
            if not line.strip() or line.lstrip().startswith("#"):
                kept.append(line)
                continue
            parts = line.split("\t")
            word = parts[0].strip()
            spoken = parts[1].strip() if len(parts) > 1 else ""
            best, best_layer = winner.get(word, (spoken, name))
            if best_layer != name and best != spoken:
                removed.append((word, spoken, best, best_layer))
                continue
            kept.append(line)
        if removed:
            print(f"{name}: {len(removed)} line(s) overruled")
            for word, spoken, best, layer in removed:
                print(f"   {word}: {spoken} -> {best} ({layer})")
            removed_total += len(removed)
            if not args.dry_run:
                path.write_text("\n".join(kept) + "\n", encoding="utf-8")

    print(f"removed {removed_total} overruled line(s)")
    if args.dry_run:
        print("(dry run: nothing written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
