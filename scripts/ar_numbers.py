#!/usr/bin/env python3
"""Digits to spoken Egyptian Arabic, because the model reads «١٩٣١» as «١٩٣٣».

    python scripts/ar_numbers.py in.txt out.txt
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

UNITS = ["", "واحد", "اتنين", "تلاتة", "أربعة", "خمسة", "ستة", "سبعة", "تمانية", "تسعة"]
TEENS = ["عشرة", "حداشر", "اتناشر", "تلاتاشر", "أربعتاشر", "خمستاشر", "ستاشر",
         "سبعتاشر", "تمنتاشر", "تسعتاشر"]
TENS = {2: "عشرين", 3: "تلاتين", 4: "أربعين", 5: "خمسين", 6: "ستين", 7: "سبعين",
        8: "تمانين", 9: "تسعين"}
HUNDREDS = {1: "مية", 2: "ميتين", 3: "تلتمية", 4: "ربعممية", 5: "خمسمية", 6: "ستمية",
            7: "سبعمية", 8: "تمنمية", 9: "تسعمية"}
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def under_100(n: int) -> str:
    if n == 0:
        return ""
    if n < 10:
        return UNITS[n]
    if n < 20:
        return TEENS[n - 10]
    tens, unit = divmod(n, 10)
    # Arabic says the unit first: واحد وتلاتين, not تلاتين وواحد
    return f"{UNITS[unit]} و{TENS[tens]}" if unit else TENS[tens]


def under_1000(n: int) -> str:
    if n == 0:
        return ""
    if n < 100:
        return under_100(n)
    hundreds, rest = divmod(n, 100)
    out = HUNDREDS[hundreds]
    return out + (f" و{under_100(rest)}" if rest else "")


def to_words(n: int) -> str:
    if n == 0:
        return "صفر"
    if n < 1000:
        return under_1000(n)
    thousands, rest = divmod(n, 1000)
    if thousands == 1:
        head = "ألف"
    elif thousands == 2:
        head = "ألفين"
    elif thousands <= 10:
        head = f"{under_1000(thousands)} تلاف"
    else:
        head = f"{under_1000(thousands)} ألف"
    return head + (f" و{under_1000(rest)}" if rest else "")


def replace_digits(text: str) -> str:
    text = text.translate(ARABIC_DIGITS)
    return re.sub(r"\d+", lambda m: to_words(int(m.group())), text)


if __name__ == "__main__":
    src = Path(sys.argv[1]).read_text(encoding="utf-8")
    out = replace_digits(src)
    Path(sys.argv[2]).write_text(out, encoding="utf-8")
    print(out[:200])
