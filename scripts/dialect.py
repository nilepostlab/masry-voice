#!/usr/bin/env python3
"""Which Egyptian dialect is this text in, and how should it be pronounced.

    python scripts/dialect.py "الكلام ده صعيدي ولا قاهري؟"
    python scripts/dialect.py --file text.txt --json

There is no open speech corpus labelled by Egyptian sub-dialect, so the dialect layer works on the
text: this reads a line, scores it against marker words that are documented for each region, and
returns a dialect with an honest confidence plus the words that decided it. With --pronounce it
also prints the pronunciation profile a front end should use for that dialect.

What the markers rest on:
  * Cairene: ق -> glottal stop, ج -> g, ث -> t/s, ذ -> d/z, and the everyday Cairo vocabulary
    (عايز، إزيك، دلوقتي، أوي، ده، أيوه، خالص، بتاع). Well documented.
  * Alexandrian: present-day urban Alexandrian shares Cairene phonology almost entirely; the
    reliable cues are lexical (مشروع for a route minibus where Cairo says ميكروباص، فلافل where
    Cairo says طعمية) and an older first-person n- verb pattern. So Alexandrian scores stay low
    unless a local word appears: the honest answer for most Alexandrian text is "Egyptian,
    probably Cairene-like".
  * Sa'idi: ق -> g, conservative /a/ where Cairene raises the vowel, and Upper Egyptian
    vocabulary (مدهاس، قعمز، علاوة، اجلح، منطال، كحروت، هفه، قبّاب) collected in the press
    dictionary of Sa'idi words and in the Sa'idi literary corpus (Eida & Habash 2025).
  * Sinai / Oasis: almost nothing written that is reliably attributable, so they are recognised
    only from explicit place vocabulary, and reported as low confidence.
"""
from __future__ import annotations

import argparse
import json
import re

MARKERS = {
    "cairene": {
        "عايز": 2, "عاوز": 2, "ازيك": 2, "إزيك": 2, "دلوقتي": 2, "أوي": 2, "اوي": 2,
        "ده": 1, "دي": 1, "دول": 1, "أيوه": 1, "ايوه": 1, "خالص": 1, "بتاع": 1,
        "حاجة": 1, "كده": 1, "مش": 1, "اللي": 1, "يعني": 1,
    },
    "alexandrian": {
        "فلافل": 2, "منشية": 2, "المنشية": 2, "رمل": 1, "محرم بك": 3,
        "بحري": 1, "اسكندرية": 1, "إسكندرية": 1,
    },
    "saidi": {
        "مدهاس": 3, "قعمز": 3, "اجلح": 3, "منطال": 3, "كحروت": 3, "هفه": 3,
        "قباب": 3, "قبّاب": 3, "زقلة": 3, "الصعيد": 1, "صعيدي": 2, "أسيوط": 1, "اسيوط": 1,
        "قنا": 1, "سوهاج": 1, "المنيا": 1, "الأقصر": 1, "الاقصر": 1, "أسوان": 1,
    },
    "sinai": {"سيناء": 3, "العريش": 3, "الشيخ زويد": 3, "نخل": 2, "الطور": 2, "بدوي": 1, "بدو": 1},
    "oasis": {"سيوة": 3, "الواحات": 3, "الداخلة": 2, "الخارجة": 2, "الفرافرة": 3, "الواحات البحرية": 3},
}

# How the front end should treat the consonants for each dialect. Only the well-attested ones are
# switched on; everything else stays at the Cairene baseline.
PRONUNCIATION = {
    "cairene":     dict(qaf="glottal", jeem="g", tha="t", dhal="d", note="Egyptian baseline"),
    "alexandrian": dict(qaf="glottal", jeem="g", tha="t", dhal="d",
                        note="Cairene baseline; cues are lexical, not phonological"),
    "saidi":       dict(qaf="g", jeem="g", tha="t", dhal="d", note="Upper Egypt: ق as g, open vowels"),
    "sinai":       dict(qaf="g", jeem="g", tha="th", dhal="dh", note="Bedouin: interdentals kept"),
    "oasis":       dict(qaf="g", jeem="g", tha="t", dhal="d", note="little documented"),
}

EGYPTIAN_TELLS = ["مش", "اللي", "ده", "دي", "بتاع", "عايز", "خالص", "كده", "حاجة", "أوي", "اوي"]

# Markers that take Egyptian suffixes (بتاع -> بتاعتي، عايز -> عايزة). Everything else must match a
# whole token: a place name only counts when it is the word itself, not a piece of a longer word.
STEMS = {"بتاع", "عايز", "عاوز", "خالص", "حاجة", "كده", "اللي", "دلوقتي", "قباب", "قبّاب",
         "مدهاس", "قعمز", "اجلح", "منطال", "كحروت", "زقلة"}


def _hit(tokens: list[str], joined: str, marker: str) -> bool:
    if " " in marker:
        return f" {marker} " in joined
    if marker in STEMS:
        return any(t == marker or (t.startswith(marker) and len(t) - len(marker) <= 3) for t in tokens)
    return marker in tokens


def classify(text: str) -> dict:
    norm = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    words = norm.split()
    joined = " " + norm + " "
    scores, evidence = {}, {}
    for dialect, markers in MARKERS.items():
        total, hits = 0, []
        for marker, weight in markers.items():
            if _hit(words, joined, marker):
                total += weight
                hits.append(marker)
        scores[dialect] = total
        evidence[dialect] = hits
    best = max(scores, key=lambda d: scores[d])
    top = scores[best]
    egyptian = sum(1 for t in EGYPTIAN_TELLS if _hit(words, joined, t))

    if top == 0:
        dialect = "egyptian-unspecified" if egyptian else "unknown"
        confidence = "low"
    else:
        dialect = best
        runner = sorted(scores.values(), reverse=True)
        margin = top - (runner[1] if len(runner) > 1 else 0)
        if dialect == "alexandrian":
            confidence = "medium" if top >= 3 and margin >= 2 else "low"
        elif dialect in ("sinai", "oasis"):
            confidence = "low"
        else:
            confidence = "high" if top >= 4 and margin >= 2 else "medium" if margin >= 1 else "low"
    profile = PRONUNCIATION.get(dialect, PRONUNCIATION["cairene"])
    return dict(dialect=dialect, confidence=confidence, scores=scores,
                evidence=evidence.get(best, []) if top else [],
                egyptian_markers=egyptian, pronunciation=profile, words=len(words))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*")
    ap.add_argument("--file", default="")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    text = " ".join(args.text) or (open(args.file, encoding="utf-8").read() if args.file else "")
    if not text.strip():
        ap.error("give a sentence or --file")
    result = classify(text)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        print(f"{result['dialect']} ({result['confidence']})")
        print("evidence:", "، ".join(result["evidence"]) or "none")
        print("pronunciation:", result["pronunciation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
