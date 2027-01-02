#!/usr/bin/env python3
"""The dictionary's next batch, from Egyptian speech: subtitle files, transcripts, or YouTube.

    python3 scripts/lexicon_sources.py --vtt out/*.ar.vtt --out /tmp/next-words.tsv
    python3 scripts/lexicon_sources.py --text notes.txt --top 40
    python3 scripts/lexicon_sources.py --ytdlp "ytsearch20:حكايات مصرية" --out /tmp/next-words.tsv

What it does with a subtitle file is what matters: auto-generated captions repeat each line two or
three times as they roll, and they carry timing lines, cue numbers and <font> tags. Counting words
straight out of the file triples every count and adds the tags' contents. This strips all of that,
counts the words a person actually said, subtracts what the lexicon already has, and writes the
rest ranked by how often it was said — the list the dictionary is filled from.

Only single words leave this script. Nothing it reads is stored: the output is a word list.

`--ytdlp` shells out to yt-dlp for the auto-generated Arabic track of each URL and needs no audio
download. YouTube rate-limits a datacenter address often enough that this path fails with
"rate-limited" for an hour at a time; that is the site answering, not a bug here.
"""
from __future__ import annotations
import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from masry_voice import lexicon        # noqa: E402

DIACRITICS = "\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670\u0653\u0654\u0655\u0640"
WORD = re.compile(r"[\u0621-\u064A]+")
TAG = re.compile(r"<[^>]{0,200}>")
TIMING = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?[.,]\d{3}\s*-->")
CUE_NO = re.compile(r"^\d+$")


def cue_texts(vtt: str) -> list[str]:
    """The spoken lines of a WebVTT/SRT file, once each, without timing, numbers or tags."""
    out: list[str] = []
    for raw in vtt.splitlines():
        line = TAG.sub("", raw).strip()
        if not line or line.upper().startswith("WEBVTT") or TIMING.match(line) or CUE_NO.match(line):
            continue
        if line.startswith(("NOTE", "STYLE", "REGION")) or line.startswith(("Kind:", "Language:")):
            continue
        # rolling captions repeat the previous line; the repeat is not a second time it was said
        if out and (line == out[-1] or line in out[-1]):
            continue
        out.append(line)
    return out


def words_of(text: str) -> list[str]:
    return WORD.findall(text.translate({ord(c): None for c in DIACRITICS}))


def key_norm(word: str) -> str:
    """A word as the lexicon would recognise it, whatever final letter the caption writer chose.

    Auto-captions write «الحكايه» where the script writes «الحكاية», and «على» where it writes
    «علي». Comparing on a normalised form keeps those out of the next-batch list instead of
    asking for a word the dictionary already has under a different spelling.
    """
    for a, b in (("ة", "ه"), ("ى", "ي"), ("أ", "ا"), ("إ", "ا"), ("آ", "ا")):
        word = word.replace(a, b)
    return word


def read_vtt(path: str) -> list[str]:
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return words_of(" ".join(cue_texts(fh.read())))


def read_text(path: str) -> list[str]:
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return words_of(fh.read())


def fetch_subtitles(url: str, workdir: str) -> list[str]:
    """The auto-generated Arabic track of one URL, as words. No audio is downloaded."""
    exe = shutil.which("yt-dlp") or sys.executable
    cmd = ([exe] if shutil.which("yt-dlp") else [sys.executable, "-m", "yt_dlp"]) + [
        "--skip-download", "--write-auto-subs", "--sub-langs", "ar.*,ar", "--sub-format", "vtt",
        "-o", os.path.join(workdir, "%(id)s.%(ext)s"), url]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise SystemExit(f"yt-dlp could not read {url}: "
                         f"{(res.stderr or res.stdout).strip().splitlines()[-1][:200]}")
    found: list[str] = []
    for name in sorted(os.listdir(workdir)):
        if name.endswith(".vtt"):
            found += read_vtt(os.path.join(workdir, name))
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vtt", nargs="*", default=[], help="WebVTT/SRT subtitle files")
    ap.add_argument("--text", nargs="*", default=[], help="plain text transcripts")
    ap.add_argument("--ytdlp", nargs="*", default=[], help="URLs or ytsearch queries for yt-dlp")
    ap.add_argument("--out", default="", help="write the uncovered words here as a TSV to fill in")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if not (args.vtt or args.text or args.ytdlp):
        ap.error("give at least one of --vtt, --text, --ytdlp")

    counts: collections.Counter[str] = collections.Counter()
    sources = 0
    for path in args.vtt:
        counts.update(read_vtt(path)); sources += 1
    for path in args.text:
        counts.update(read_text(path)); sources += 1
    for url in args.ytdlp:
        with tempfile.TemporaryDirectory() as tmp:
            counts.update(fetch_subtitles(url, tmp)); sources += 1

    known = {key_norm(w) for w in lexicon.load()}
    total = sum(counts.values())
    covered = sum(n for w, n in counts.items() if key_norm(w) in known)
    uncovered = [(w, n) for w, n in counts.most_common() if key_norm(w) not in known]
    report = {"sources": sources, "tokens": total, "unique": len(counts),
              "coverage": round(covered / total, 4) if total else 0.0,
              "uncovered": [{"word": w, "count": n} for w, n in uncovered[:args.top]]}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("# written<TAB>spoken<TAB>alternative -- fill the middle column, Egyptian not Fusha\n")
            for w, n in uncovered:
                fh.write(f"{w}\t\t# {n}\n")
        report["out"] = args.out

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"{sources} source(s), {total} words, {len(counts)} different; "
              f"the lexicon has {covered} of them ({report['coverage']:.1%})")
        for w, n in uncovered[:args.top]:
            print(f"  {n:5d}  {w}")
        if args.out:
            print(f"wrote {len(uncovered)} uncovered words to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
