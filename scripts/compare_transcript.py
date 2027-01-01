#!/usr/bin/env python3
"""Compare what a voice said with what it was supposed to say.

    python scripts/compare_transcript.py --expected script.txt --heard transcript.txt

Same normalisation as word_diff.py (hamza forms, ة/ه, ى/ي, diacritics and punctuation are noise),
so the output is pronunciation errors and not spelling variants. Use it when the transcript comes
from somewhere other than our own whisper run, for example a sample rendered on Colab.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re

DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")


def norm(w: str) -> str:
    w = DIACRITICS.sub("", w)
    w = re.sub(r"[^\u0621-\u063A\u0641-\u064A0-9]", "", w)
    w = w.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    return w.replace("ى", "ي").replace("ة", "ه")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected", required=True)
    ap.add_argument("--heard", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    exp = [w for w in (norm(x) for x in open(args.expected, encoding="utf-8").read().split()) if w]
    heard = [w for w in (norm(x) for x in open(args.heard, encoding="utf-8").read().split()) if w]

    sm = difflib.SequenceMatcher(a=exp, b=heard, autojunk=False)
    diffs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        diffs.append(dict(kind=tag, expected=" ".join(exp[i1:i2]), heard=" ".join(heard[j1:j2]),
                          position=i1))
    matched = sum(b.size for b in sm.get_matching_blocks())
    report = dict(expected_words=len(exp), heard_words=len(heard), matched_words=matched,
                  match_ratio=round(matched / max(len(exp), 1), 3),
                  errors=len(diffs), differences=diffs)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        print(f"{report['errors']} errors in {report['expected_words']} words "
              f"({report['match_ratio']:.0%} matched)")
        for d in diffs:
            print(f"  [{d['kind']}] expected «{d['expected']}» heard «{d['heard']}»")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
