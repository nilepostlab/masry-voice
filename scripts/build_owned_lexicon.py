#!/usr/bin/env python3
"""Grow the owned layer: the words of the show's own scripts, vocalised against the reference.

    python3 scripts/build_owned_lexicon.py script1.txt script2.txt --espeak /path/to/espeak-ng

The dictionary was built from the show's scripts, but most of its entries were cross-checked
against open corpora, so a large part of it is borrowed. This script takes the scripts themselves,
keeps the words no layer carries yet, and writes a reading for each one **from the reference the
rest of the dictionary was built against**: the forked `arz` espeak-ng of the tiny-voca front end.

A reading counts as verified when the marks we write make the reference say the same vowels it
says for the bare word -- the same rule `docs/lexicon.md` states for every other entry. A word
whose marks do not survive that round trip is not guessed: it is recorded in
`lexicon/eg-pron.unverified.tsv` with no marks, the way the candidate file already works.

The script text is never stored here: it is read, its words are counted, and only words and
readings are written out. `lexicon/owned/episode-scripts.tsv` holds the result.
"""
from __future__ import annotations
import argparse
import collections
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from masry_voice import lexicon, paths        # noqa: E402

DIACRITICS = "\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670\u0653\u0654\u0655\u0640"
WORD = re.compile(r"[\u0621-\u064A]+")

FATHA, DAMMA, KASRA, SUKUN, SHADDA = "\u064E", "\u064F", "\u0650", "\u0652", "\u0651"
MARKS = FATHA + DAMMA + KASRA + SUKUN + SHADDA
VOWEL_CHARS = set("aiueo")
SHORT = {"a": FATHA, "i": KASRA, "u": DAMMA, "e": KASRA, "o": DAMMA, "ə": FATHA}
LONG_OF = {"a": "ا", "i": "ي", "u": "و", "e": "ي", "o": "و"}

# what each letter can come out as, in the reference's own IPA
CONS = {
    "ب": {"b"}, "ت": {"t"}, "ث": {"t", "s", "θ"}, "ج": {"ɡ", "g", "ʒ", "dʒ"}, "ح": {"ħ", "h"},
    "خ": {"x", "χ"}, "د": {"d"}, "ذ": {"z", "d", "ð"}, "ر": {"r", "ɾ"}, "ز": {"z"},
    "س": {"s"}, "ش": {"ʃ"}, "ص": {"sˤ", "s"}, "ض": {"dˤ", "d"}, "ط": {"tˤ", "t"},
    "ظ": {"ðˤ", "zˤ", "z", "dˤ"}, "ع": {"ʕ", "ʔ"}, "غ": {"ɣ", "ɡ", "q"},
    "ف": {"f", "v"}, "ق": {"ʔ", "q", "ɡ", "k"}, "ك": {"k"}, "ل": {"l", "ɫ"},
    "م": {"m"}, "ن": {"n"}, "ه": {"h"}, "ة": {"t", "h"}, "ء": {"ʔ"},
    "أ": {"ʔ"}, "إ": {"ʔ"}, "آ": {"ʔ"}, "ؤ": {"ʔ", "w"}, "ئ": {"ʔ", "j"},
    "ا": {"ʔ"}, "و": {"w", "v"}, "ي": {"j"}, "ى": set(),
}
CARRIER = {"ا": "a", "ى": "a", "و": "u", "ي": "i"}
ARTICLE_PREFIXES = ("وال", "فال", "بال", "كال", "لال")


class Reference:
    """The forked `arz` espeak-ng: one IPA line per input word."""

    def __init__(self, binary: str, data: str | None = None, cache: str | None = None):
        self.binary = binary
        self.env = dict(os.environ)
        if not data:
            # a build puts the data next to the binary: <root>/src/espeak-ng, <root>/espeak-ng-data
            guess = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(binary))),
                                 "espeak-ng-data")
            data = guess if os.path.isdir(guess) else ""
        if data:
            self.env["ESPEAK_DATA_PATH"] = data
        self.cache = cache
        self.known = {}
        if cache and os.path.exists(cache):
            self.known = json.load(open(cache, encoding="utf-8"))

    def __call__(self, words: list[str]) -> list[str]:
        todo = [w for w in dict.fromkeys(words) if w not in self.known]
        for i in range(0, len(todo), 200):
            chunk = todo[i:i + 200]
            proc = subprocess.run([self.binary, "-v", "arz", "-q", "--ipa", "--sep=|",
                                   "-f", "/dev/stdin"],
                                  input="\n".join(chunk), capture_output=True, text=True,
                                  env=self.env)
            lines = proc.stdout.split("\n")
            if len(lines) < len(chunk):
                raise SystemExit(f"the reference returned {len(lines)} lines for {len(chunk)} words")
            for word, line in zip(chunk, lines):
                self.known[word] = line.strip()
        if self.cache:
            json.dump(self.known, open(self.cache, "w", encoding="utf-8"), ensure_ascii=False)
        return [self.known.get(w, "") for w in words]


def parse(ipa: str):
    """IPA -> (leading vowel, [(consonant, geminate, vowel after)])."""
    segs = [s for s in ipa.replace("ˈ", "").replace("ˌ", "").split("|") if s]
    lead, out, i = None, [], 0
    if segs and any(c in segs[0] for c in VOWEL_CHARS):
        lead, i = segs[0].replace("ː", ""), 1
    while i < len(segs):
        seg = segs[i]
        if any(c in seg for c in VOWEL_CHARS):
            if out:
                out[-1][2] = seg
            i += 1
            continue
        gem = False
        if i + 1 < len(segs) and segs[i + 1] == seg:
            gem, i = True, i + 1
        vow = None
        if i + 1 < len(segs) and any(c in segs[i + 1] for c in VOWEL_CHARS):
            vow = segs[i + 1]
            i += 1
        out.append([seg, gem, vow])
        i += 1
    return lead, out


def align(letters, cons):
    """Which letter each IPA consonant belongs to, cheapest alignment first."""
    n, m = len(letters), len(cons)
    INF = 10 ** 6
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if cost[i][j] >= INF:
                continue
            if i < n and j < m:
                letter, seg = letters[i], cons[j][0]
                if seg in CONS.get(letter, set()):
                    step = 0
                elif letter in CARRIER and seg == LONG_OF.get(CARRIER[letter]):
                    step = 1
                else:
                    step = 3
                if cost[i][j] + step < cost[i + 1][j + 1]:
                    cost[i + 1][j + 1] = cost[i][j] + step
                    back[i + 1][j + 1] = ("pair", i, j)
            if i < n:
                skip_letter = 0 if letters[i] in CARRIER or letters[i] in "اأإآ" else 1
                if cost[i][j] + skip_letter < cost[i + 1][j]:
                    cost[i + 1][j] = cost[i][j] + skip_letter
                    back[i + 1][j] = ("skip", i, j)
            if j < m and cost[i][j] + 4 < cost[i][j + 1]:
                cost[i][j + 1] = cost[i][j] + 4
                back[i][j + 1] = ("drop", i, j)
    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        step = back[i][j]
        if step is None:
            break
        kind, pi, pj = step
        if kind == "pair":
            pairs.append((pi, pj))
        i, j = pi, pj
    pairs.reverse()
    return pairs


def diacritize(word: str, ipa: str) -> str:
    """The word with marks that should make the reference say `ipa`."""
    letters = [c for c in word if c not in DIACRITICS]
    lead, cons = parse(ipa)
    marks = {}
    for li, ci in align(letters, cons):
        seg, gem, vow = cons[ci]
        mark = SHADDA if gem else ""
        if vow:
            mark += SHORT.get(vow.replace("ː", ""), FATHA)
        elif ci < len(cons) - 1:
            mark += SUKUN
        marks[li] = mark
    if lead and letters and letters[0] in "اأإآ" and 0 not in marks:
        marks[0] = SHORT.get(lead, FATHA)

    # the article: «ال» carries no vowel of its own, exactly as docs/lexicon.md says, and the
    # vowel of a preposition in front of it belongs to the preposition
    bare = "".join(letters)
    article = None
    if bare.startswith("ال") and len(letters) > 2 and letters[2] not in "اأإآ":
        article = (0, 1)
    elif bare.startswith(ARTICLE_PREFIXES) and len(letters) > 3 and letters[3] not in "اأإآ":
        article = (1, 2)
    if article:
        marks[article[0]] = ""
        marks[article[1]] = ""
    # a final ة takes no mark; the vowel before it is the letter's own
    if letters and letters[-1] == "ة":
        marks[len(letters) - 1] = ""
    return "".join(L + marks.get(i, "") for i, L in enumerate(letters))


def vowel_key(ipa: str) -> list[str]:
    return [s.replace("ˈ", "").replace("ˌ", "") for s in ipa.split("|")
            if s and any(c in s for c in VOWEL_CHARS)]


def consonant_key(ipa: str) -> list[str]:
    out = []
    for seg in ipa.replace("ˈ", "").replace("ˌ", "").split("|"):
        if seg and not any(c in seg for c in VOWEL_CHARS):
            if out and out[-1] == seg:
                continue
            out.append(seg)
    return out


def words_of(path: str) -> list[str]:
    text = open(path, encoding="utf-8-sig").read()
    return WORD.findall(text.translate({ord(c): None for c in DIACRITICS}))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("text", nargs="+", help="the episode scripts, as text files")
    ap.add_argument("--espeak", default=os.environ.get("ARZ_ESPEAK", ""),
                    help="the forked arz espeak-ng binary (or set ARZ_ESPEAK)")
    ap.add_argument("--data", default=os.environ.get("ESPEAK_DATA_PATH", ""),
                    help="the espeak-ng-data directory (defaults to ESPEAK_DATA_PATH)")
    ap.add_argument("--cache", default="", help="keep the reference's output between runs")
    ap.add_argument("--out", default="", help="write the owned layer here")
    ap.add_argument("--candidates", default="", help="append the unresolved words to this file")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if not args.espeak:
        raise SystemExit("masry-voice: pass --espeak or set ARZ_ESPEAK to the forked arz build")

    counts: collections.Counter[str] = collections.Counter()
    for path in args.text:
        counts.update(words_of(path))

    table = lexicon.load(include_unverified=True)
    known = set(table)
    # the owned layer is this script's own output: a word it already holds must be re-derived,
    # not skipped, or a second run would empty the file it just wrote
    owned_dir = paths.find("lexicon", lexicon.OWNED)
    if owned_dir:
        for path in sorted(owned_dir.glob("*.tsv")):
            known -= set(lexicon._read(str(path)))
    for name in ("eg-pron.plain.tsv", "en-pron.tsv"):
        found = paths.find("lexicon", name)
        if found:
            known |= set(lexicon._read(str(found)))
    new = [(w, n) for w, n in counts.most_common() if w not in known]

    ref = Reference(args.espeak, args.data or None, args.cache or None)
    words = [w for w, _ in new]
    bare_ipa = ref(words)
    marked = [diacritize(w, ipa) for w, ipa in zip(words, bare_ipa)]
    marked_ipa = ref(marked)

    verified, held = [], []
    for (word, n), ipa, spelled, again in zip(new, bare_ipa, marked, marked_ipa):
        ok = (ipa and again and vowel_key(ipa) == vowel_key(again)
              and consonant_key(ipa) == consonant_key(again) and spelled != word)
        (verified if ok else held).append((word, spelled if ok else "", n, ipa, again))

    report = {
        "tokens": sum(counts.values()),
        "unique": len(counts),
        "already_known": len(counts) - len(new),
        "new": len(new),
        "verified": len(verified),
        "held": len(held),
        "files": len(args.text),
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("# The owned layer: words from the show's own episode scripts.\n")
            fh.write("#\n")
            fh.write("# These words are Youssef's: they were written for «بعد نص الليل» and they come\n")
            fh.write("# from no corpus anyone else licensed. The repository's own licence covers them, and\n")
            fh.write("# unlike lexicon/imported/ nothing here is borrowed, so nothing here carries a\n")
            fh.write("# second licence.\n")
            fh.write("#\n")
            fh.write("# Each reading was written against the reference the rest of the dictionary uses:\n")
            fh.write("# the forked arz espeak-ng. A line is here only when its marks make the reference\n")
            fh.write("# say the same vowels it says for the bare word; scripts/build_owned_lexicon.py\n")
            fh.write("# does that check, and words that fail it go to eg-pron.unverified.tsv unmarked.\n")
            fh.write("#\n")
            fh.write("# The script text itself is not stored: words and readings only.\n")
            fh.write("#\n")
            fh.write("# written<TAB>spoken\n")
            for word, spelled, *_ in sorted(verified):
                fh.write(f"{word}\t{spelled}\n")
        report["out"] = args.out
    if args.out and verified:
        # a word the reference now confirms leaves the candidate file: it is not carried twice
        found = paths.find("lexicon", lexicon.UNVERIFIED)
        if found:
            keep = []
            confirmed = {w for w, *_ in verified}
            for line in found.read_text(encoding="utf-8").splitlines():
                key = line.split("\t")[0]
                if key in confirmed and not line.startswith("#"):
                    continue
                keep.append(line)
            found.write_text("\n".join(keep) + "\n", encoding="utf-8")
    if args.candidates and held:
        with open(args.candidates, "a", encoding="utf-8") as fh:
            fh.write("\n# from the show's own episode scripts: the reference could not be matched\n")
            for word, _, n, ipa, again in sorted(held):
                fh.write(f"{word}\t\t# {n}\n")
        report["candidates"] = args.candidates
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"{report['tokens']} words, {report['unique']} different; "
              f"{report['already_known']} already in the lexicon, {report['new']} new")
        print(f"verified against the reference: {report['verified']}; held as candidates: {report['held']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
