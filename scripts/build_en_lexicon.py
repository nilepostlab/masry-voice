#!/usr/bin/env python3
"""Turn CMUdict into the English layer of the pronunciation dictionary.

    python3 scripts/build_en_lexicon.py cmudict.dict --out lexicon/en-pron.tsv

Why a layer and not the engine's own English: the show's narration is Egyptian Arabic with an
English word dropped into the sentence, and every engine here is an *Arabic* engine. Handed
`test`, the Arabic front end either reads it letter by letter or asks for an English phonemiser
that may not be installed. Handed `تِست`, every engine in the pipeline reads it as "test" with an
Egyptian accent, which is what a narrator does with a foreign word.

The mapping is ARPAbet -> Arabic letters, one letter per sound, with the vowel marks that force
the reading. It was checked the way docs/dialect-sources.md checks the dialect layers: through
the forked espeak-ng the tiny-voca front end builds (`-v ar -q --ipa`), not by eye.

  پ  p        ب  b       ت  t       د  d       ك  k       گ  g (Egyptian says /g/)
  ف  f, v     ث  th      ذ  dh      س  s       ز  z       ش  sh
  تش tʃ       ج  dʒ, ʒ    ن  n, ŋ    ل  l       ر  r       م  m       ه  h
  و  w        ي  y

  ِي iː       ِ  ɪ       ِي eɪ     ِ  ɛ       َ  æ, ə    ا  ɑː
  ُو uː, oʊ   ُ  ʊ       َر ɜːr     َاو aʊ     َاي aɪ     ُوي ɔɪ

A letter the fork drops on the floor is not used: ڤ (v) and چ (tʃ) came out as nothing at all in
`فيديو` and `چاي`, so v is written ف and tʃ is written تش. ɡ is written گ because the fork maps it
to /g/, and ج in the Cairene rules also reads /g/, so either works.

Nothing here is a measurement of how a speaker says the word: it is a rule applied to a
dictionary's phonemes. The file says so in its header, and it is regenerated, not edited.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# ARPAbet -> Arabic. Longest first so the two-letter phones win over their first letter.
CONSONANTS = {
    "CH": "تش", "TH": "ث", "DH": "ذ", "SH": "ش", "ZH": "ج", "JH": "ج", "NG": "ن",
    "P": "پ", "B": "ب", "T": "ت", "D": "د", "K": "ك", "G": "گ", "F": "ف", "V": "ف",
    "S": "س", "Z": "ز", "M": "م", "N": "ن", "L": "ل", "R": "ر", "W": "و", "Y": "ي",
    "HH": "ه",
}

# ARPAbet vowel -> (mark written after the consonant, carrier when it starts a word)
VOWELS = {
    "IY": ("ِي", "إِي"), "IH": ("ِ", "إِ"), "EY": ("ِي", "إِي"),
    "EH": ("ِ", "إِ"), "AE": ("َ", "أَ"), "AH": ("َ", "أَ"), "AA": ("ا", "ا"),
    "AO": ("ُو", "أُو"), "OW": ("ُو", "أُو"), "UH": ("ُ", "أُ"), "UW": ("ُو", "أُو"),
    "ER": ("َر", "أَر"), "AW": ("َاو", "أَاو"), "AY": ("َاي", "أَاي"), "OY": ("ُوي", "أُوي"),
}

WORD = re.compile(r"^[a-z][a-z'\-]*$")

# The layer is American English, because the voice is: CMUdict is an American dictionary and the
# engines read `tomato` the American way. A handful of British spellings sit in it too (colour,
# centre, realise, aluminium, tyre …), and a narrator who writes one of those still says the
# American word. They are dropped here rather than read, so the layer says what it is: en-US.
# Spellings both countries use -- grey, towards, learnt, dialogue, catalogue, monologue -- stay.
BRITISH = frozenset("""
ageing aluminium amongst anaemia analyse analysed analyses analysing
apologise apologised apologises apologising armour authorise authorised authorises
authorising behaviour behavioural behaviours calibre cancelled cancelling centre
centred centres cheque cheques clamour colour coloured colourful
colouring colours criticise criticised criticises criticising defence diarrhoea
draught draughts emphasise emphasised emphasises emphasising endeavour endeavours
favour favoured favourite favourites favours fibre fibres flavour
flavours gynaecology harbour harbours honour honourable honoured honours
humour humours jewellery judgement judgements kerb labour laboured
labours licence licences litre litres lustre manoeuvre manoeuvred
manoeuvres maths maximise maximises memorise metre metres minimise
minimises modelled modelling neighbour neighbourhood neighbours odour odours
oesophagus offence offences optimise optimised optimises optimising organisation
organisations organise organised organises organising paediatric plough ploughs
practise practised practising pretence prioritise prioritised prioritises prioritising
programme programmes realise realised realises realising recognise recognised
recognises recognising rumour rumours savour savoury sceptic sceptical
sombre specialise specialised specialises specialising spectre storey storeys
summarise summarised summarises summarising theatre theatres travelled traveller
travellers travelling tyre tyres utilise utilised utilises utilising
valour vapour vapours whilst
""".split())


def pronounce(phones: list[str]) -> str:
    """One CMUdict pronunciation as an Arabic spelling. Stress digits are dropped."""
    out: list[str] = []
    started = False
    for phone in phones:
        phone = re.sub(r"\d$", "", phone)
        if phone in VOWELS:
            mark, carrier = VOWELS[phone]
            out.append(mark if started else carrier)
            started = True
        elif phone in CONSONANTS:
            out.append(CONSONANTS[phone])
            started = True
        # anything else (a pause, a stray symbol) is dropped rather than guessed
    text = "".join(out)
    return text.strip()


def entries(path: Path):
    """word -> the first pronunciation CMUdict gives it. Alternates are marked word(2)."""
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith(";;;"):
            continue
        line = line.split("#", 1)[0]        # CMUdict comments a few lines after the phones
        parts = line.split()
        if len(parts) < 2:
            continue
        word = parts[0]
        if "(" in word:                      # an alternate pronunciation: the first one stands
            continue
        word = word.lower()
        if not WORD.match(word) or word in seen or word in BRITISH:
            continue
        spoken = pronounce(parts[1:])
        if not spoken:
            continue
        seen.add(word)
        yield word, spoken


HEADER = """\
# Egyptian pronunciation dictionary — ENGLISH entries, from CMUdict.
#
#   written<TAB>spoken
#
# What this file is: English words the narrator may say inside an Egyptian sentence, spelled the
# way the Arabic front end has to read them. «test» becomes «تِست»: every engine in this pipeline
# is an Arabic engine, and handed Latin letters it either spells them out or asks for an English
# phonemiser that may not be installed. Handed an Arabic spelling it says the word with an
# Egyptian accent, which is what a narrator does with a foreign word anyway.
#
# NOT a measurement: every line is ARPAbet -> Arabic letters, applied by rule to CMUdict's
# phonemes. Nobody has listened to it. A word whose English pronunciation you care about should be
# written by hand in eg.tsv, which is read first and wins over this file.
#
# The mapping, checked against the forked espeak-ng the tiny-voca front end builds
# (``-v ar -q --ipa``), is in scripts/build_en_lexicon.py. Regenerate with:
#
#   python3 scripts/build_en_lexicon.py cmudict.dict --out lexicon/en-pron.tsv
#
# Source: CMUdict (Carnegie Mellon Pronouncing Dictionary), BSD-2-Clause. See NOTICE.
#
# American English (en-US). CMUdict is an American dictionary and every reading here is the
# American one: `schedule` is سكِجُل, not شيدول; `tomato` is تَمِيتُو, not تَمَاتُو. The British
# spellings CMUdict also carries (colour, centre, realise, aluminium, tyre ...) are not in this
# file: a narrator who writes one of those still says the American word. Spellings both countries
# use -- grey, towards, learnt, dialogue, catalogue -- stay.
# Generated: {count} words.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmudict", help="cmudict.dict, as published by cmusphinx/cmudict")
    ap.add_argument("--out", default="lexicon/en-pron.tsv")
    args = ap.parse_args(argv)

    source = Path(args.cmudict)
    if not source.exists():
        raise SystemExit(f"no CMUdict at {source}. It is published at "
                         f"https://github.com/cmusphinx/cmudict (cmudict.dict).")
    rows = list(entries(source))
    if len(rows) < 1000:
        raise SystemExit(f"{source} gave only {len(rows)} words; that does not look like CMUdict")

    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        fh.write(HEADER.format(count=len(rows)))
        for word, spoken in rows:
            fh.write(f"{word}\t{spoken}\n")
    print(f"{len(rows)} English words -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
