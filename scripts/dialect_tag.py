#!/usr/bin/env python3
"""Tag every clip in a manifest with its dialect and its register, and report the hours.

    python scripts/dialect_tag.py --manifest data/speakers/manifest.csv --out data/speakers/manifest_tagged.csv

Two independent labels per clip, because they answer different questions:

  dialect   which regional variety the words belong to (cairene / alexandrian / saidi / sinai /
            oasis / egyptian-unspecified / unknown), from scripts/dialect.py. On read speech this is
            mostly a check that no regional variety is present, not a fine-grained classification.
  register  whether the sentence is colloquial Egyptian or Modern Standard Arabic read aloud. Read
            corpora (FLEURS is Wikipedia text read by Egyptian speakers) carry MSA sentences in an
            Egyptian mouth: the accent is Egyptian, the language is not. A podcast voice needs the
            colloquial register, so the two must not be added up as one number.

Output columns added: dialect, dialect_conf, register, qaf_tokens, words.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dialect import classify  # noqa: E402

# Function words that only MSA uses, and ones that only colloquial Egyptian uses. Both lists are
# matched as whole tokens after stripping punctuation, never as substrings ("بين" must not fire on
# "بيننا").
MSA_WORDS = {"الذي", "التي", "الذين", "هذه", "هذا", "هؤلاء", "ذلك", "تلك", "كانت", "سوف", "ليس",
             "حيث", "كما", "هناك", "الآن", "أيضا", "كذلك", "فقط", "بشكل", "يمكن", "بينما", "ثم",
             "إن", "أن", "لم", "لن", "قد", "عندما"}
EGY_WORDS = {"مش", "اللي", "ده", "دي", "دول", "بتاع", "عايز", "عاوز", "خالص", "كده", "حاجة", "أوي",
             "اوي", "دلوقتي", "ازيك", "إزيك", "ايوه", "أيوه", "علشان", "عشان", "احنا", "إحنا",
             "انتو", "بتاعتي", "كمان"}


def tokens(text: str) -> list[str]:
    return [w for w in re.sub(r"[^\u0600-\u06FF\s]", " ", text).split() if w]


def tag(text: str) -> dict:
    d = classify(text)
    words = tokens(text)
    msa = sum(1 for w in words if w in MSA_WORDS)
    egy = sum(1 for w in words if w in EGY_WORDS)
    register = "colloquial" if egy > msa else "msa" if msa > egy else "neutral"
    return dict(dialect=d["dialect"], dialect_conf=d["confidence"], register=register,
                qaf_tokens=sum(1 for w in words if "ق" in w), words=len(words))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--delimiter", default="|")
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter=args.delimiter)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    if not rows:
        print("empty manifest", file=sys.stderr)
        return 1

    hours = collections.defaultdict(float)
    clips = collections.Counter()
    by_dialect = collections.defaultdict(lambda: [0, 0.0])
    by_register = collections.defaultdict(lambda: [0, 0.0])
    by_source = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
    by_source_reg = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
    by_speaker = collections.defaultdict(collections.Counter)
    total_h = 0.0
    for r in rows:
        t = tag(r.get("text", ""))
        h = float(r.get("seconds") or 0.0) / 3600.0
        total_h += h
        r.update({k: t[k] for k in ("dialect", "dialect_conf", "register", "qaf_tokens", "words")})
        by_dialect[t["dialect"]][0] += 1
        by_dialect[t["dialect"]][1] += h
        by_register[t["register"]][0] += 1
        by_register[t["register"]][1] += h
        src = r.get("source", "?")
        by_source[src][t["dialect"]][0] += 1
        by_source[src][t["dialect"]][1] += h
        by_source_reg[src][t["register"]][0] += 1
        by_source_reg[src][t["register"]][1] += h
        by_speaker[r.get("speaker", "?")][t["register"]] += 1

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields + ["dialect", "dialect_conf", "register",
                                                        "qaf_tokens", "words"], delimiter="|")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.out} ({len(rows)} rows)")

    def show(name, table, base=None):
        base = sum(v[1] for v in table.values()) if base is None else base
        print(f"\n== {name} (total {base:.2f} h)")
        for k in sorted(table, key=lambda x: -table[x][1]):
            n, h = table[k]
            print(f"  {k:22s} {n:5d} clips  {h:6.2f} h  {100*h/max(base,1e-9):5.1f}%")

    show("dialect", by_dialect)
    show("register", by_register)
    for src in sorted(by_source):
        show(f"source={src} dialect", by_source[src])
        show(f"source={src} register", by_source_reg[src])

    report = dict(total_hours=round(total_h, 2), clips=len(rows),
                  dialect={k: dict(clips=v[0], hours=round(v[1], 2)) for k, v in by_dialect.items()},
                  register={k: dict(clips=v[0], hours=round(v[1], 2)) for k, v in by_register.items()},
                  by_source={s: dict(
                      dialect={k: dict(clips=v[0], hours=round(v[1], 2)) for k, v in d.items()},
                      register={k: dict(clips=v[0], hours=round(v[1], 2))
                                for k, v in by_source_reg[s].items()})
                             for s, d in by_source.items()})
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
