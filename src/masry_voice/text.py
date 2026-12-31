"""Egyptian Arabic text front end: numbers, dates, times and a few abbreviations
become spoken words before any model sees them.

Why this exists: a TTS model handed "١٩٣١" decides for itself how to read it, and
small models read it badly. Spoken out, the same model gets it right.
"""
from __future__ import annotations
import re

ONES = ["صفر", "واحد", "اتنين", "تلاتة", "أربعة", "خمسة", "ستة", "سبعة", "تمانية", "تسعة"]
ONES_F = ["صفر", "واحدة", "اتنين", "تلاتة", "أربعة", "خمسة", "ستة", "سبعة", "تمانية", "تسعة"]
TEENS = {10: "عشرة", 11: "حداشر", 12: "اتناشر", 13: "تلتاشر", 14: "أربعتاشر", 15: "خمستاشر",
         16: "ستاشر", 17: "سبعتاشر", 18: "تمنتاشر", 19: "تسعتاشر"}
TENS = {20: "عشرين", 30: "تلاتين", 40: "أربعين", 50: "خمسين", 60: "ستين", 70: "سبعين",
        80: "تمنين", 90: "تسعين"}
HUND = {100: "مية", 200: "ميتين", 300: "تلتمية", 400: "أربعمية", 500: "خمسمية", 600: "ستمية",
        700: "سبعمية", 800: "تمنممية", 900: "تسعمية"}

AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _under100(n: int, fem: bool = False) -> str:
    if n < 10:
        return (ONES_F if fem else ONES)[n]
    if n < 20:
        return TEENS[n]
    t, o = divmod(n, 10)
    if o:
        return (ONES_F if fem else ONES)[o] + " و" + TENS[t * 10]
    return TENS[t * 10]


def _under1000(n: int, fem: bool = False) -> str:
    if n < 100:
        return _under100(n, fem)
    h, r = divmod(n, 100)
    return HUND[h * 100] + ((" و" + _under100(r, fem)) if r else "")


def cardinal(n: int, fem: bool = False) -> str:
    """1931 -> ألف وتسعمية وواحد وتلاتين"""
    if n < 0:
        return "سالب " + cardinal(-n, fem)
    if n < 1000:
        return _under1000(n, fem)
    parts = []
    for val, (one, two, few, many) in [(10 ** 9, ("مليار", "مليارين", "مليار", "مليار")),
                                      (10 ** 6, ("مليون", "مليونين", "ملايين", "مليون")),
                                      (1000, ("ألف", "ألفين", "آلاف", "ألف"))]:
        if n >= val:
            q, n = divmod(n, val)
            if q == 1:
                parts.append(one)
            elif q == 2:
                parts.append(two)
            # Egyptian pluralises only 3-10: «تلاتة آلاف», but «خمسين ألف»
            else:
                parts.append(_under1000(q) + " " + (few if q <= 10 else many))
    if n:
        parts.append(_under1000(n, fem))
    return " و".join(parts)


def ordinal(n: int) -> str:
    """1 -> الأول ... 10 -> العاشر (masculine, for dates and ranks)"""
    names = {1: "الأول", 2: "التاني", 3: "التالت", 4: "الرابع", 5: "الخامس",
             6: "السادس", 7: "السابع", 8: "التامن", 9: "التاسع", 10: "العاشر",
             11: "الحادي عشر", 12: "الاتناشر"}
    return names.get(n, "ال" + cardinal(n))


# Order matters. A year followed by «م.» means AD, so that rule has to run before the
# title rule that reads «م.» as «المهندس» — otherwise ١٩٩٠ م. comes out «… المهندس».
ABBREV = [
    (r"(?<=\d{4})\s*م\.?", " ميلادي"),   # ١٩٩٠م and ١٩٩٠ م: a year, so AD
    (r"(?<=\d)\s*م\.", " ميلادي"),
    (r"\bق\.\s*م\.?", "قبل الميلاد"),
    (r"\bد\.\s*", "الدكتور "), (r"\bم\.\s*", "المهندس "), (r"\bأ\.\s*", "الأستاذ "),
    (r"&", " و "), (r"\+", " زائد "), (r"=", " يساوي "), (r"%", " في المية "),
]


def spoken_number(s: str) -> str:
    """A numeral with an optional fraction, as words: 3.5 -> تلاتة فاصلة خمسة"""
    whole, _, frac = s.replace(",", ".").partition(".")
    out = cardinal(int(whole or 0))
    if frac:
        out += " فاصلة " + " ".join(cardinal(int(d)) for d in frac)
    return out


def normalize(text: str) -> str:
    """Digits, years, dates, times, decimals, percentages and a few symbols to spoken Egyptian."""
    t = text.translate(AR_DIGITS)

    # a date with a year, either separator: 12/5/1931 or 12-5-1931
    def _date3(m):
        d, mo, y = m.group(1), m.group(2), m.group(3)
        return f"{ordinal(int(d))} من {ordinal(int(mo))} سنة {cardinal(int(y))}"

    # a date without a year is written with a slash: 12/5
    def _date2(m):
        return f"{ordinal(int(m.group(1)))} من {ordinal(int(m.group(2)))}"

    # a hyphen between two numbers is a range, not a date: 3-5 -> تلاتة إلى خمسة
    def _range(m):
        out = f"{spoken_number(m.group(1))} إلى {spoken_number(m.group(2))}"
        return out + (" في المية" if m.group(3) else "")

    t = re.sub(r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})(?!\d)", _date3, t)
    t = re.sub(r"(?<!\d)(\d{1,2})/(\d{1,2})(?![\d/])", _date2, t)
    t = re.sub(r"(?<!\d)(\d{1,4})\s*-\s*(\d{1,4})(\s*[%٪])?(?!\d)", _range, t)

    # a minus glued to its number is a negative, not a dash: -5 -> سالب خمسة
    t = re.sub(r"(?<![\d\w])[-\u2212](?=\d)", " سالب ", t)

    # times: 12:30
    def _time(m):
        h, mi = int(m.group(1)), int(m.group(2))
        return cardinal(h) + ((" و" + cardinal(mi)) if mi else "")
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b", _time, t)

    # percentages and decimals, fraction included: 3.5% is not 3%
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*[%٪]", lambda m: spoken_number(m.group(1)) + " في المية", t)
    t = re.sub(r"\b(\d+)[.,](\d+)\b", lambda m: spoken_number(m.group(1) + "." + m.group(2)), t)

    for pat, rep in ABBREV:
        t = re.sub(pat, rep, t)

    # plain numbers, years included. \b does not fire between an Arabic letter and a
    # digit (both are word characters), so «و١٨» used to keep its digits; lookarounds
    # on digits alone catch a number glued to a letter, and long numbers too.
    t = re.sub(r"(?<!\d)(\d{1,12})(?!\d)", lambda m: cardinal(int(m.group(1))), t)

    # tidy the space left by symbols
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([،.!؟:;])", r"\1", t)
    return t.strip()
