"""Property checks over generated inputs, not one example per rule.

No extra dependency: `random.Random(seed)` gives a reproducible corpus, and each property is
written so a failure prints the input that broke it.
"""
import random
import re

import pytest

from masry_voice.render import render_line
from masry_voice.script import split_at_numbers
from masry_voice.text import cardinal, normalize

from conftest import StubEngine

AR = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
WORDS = ["الحكاية", "بدأت", "في", "قرية", "صغيرة", "على", "طرف", "الدلتا", "قال", "الشيخ",
         "الناس", "اللي", "يسمع", "خبط", "تحت", "الأرض", "بالليل", "مش", "ميت", "وفي",
         "الليلة", "التالتة", "سمعوا"]
PUNCT = ["", "،", ".", "!", "؟", ":", "«»", "()"]
SIGNS = ["", "٪", "%"]


def arabic(n: int) -> str:
    return str(n).translate(AR)


def sample_numbers(rng, count=200):
    out = []
    for _ in range(count):
        kind = rng.choice(["small", "medium", "large", "huge"])
        if kind == "small":
            out.append(rng.randint(0, 999))
        elif kind == "medium":
            out.append(rng.randint(1000, 999999))
        elif kind == "large":
            out.append(rng.randint(10 ** 6, 10 ** 9 - 1))
        else:
            out.append(rng.randint(10 ** 9, 10 ** 12 - 1))
    return out


def corpus(rng, count=120):
    """Lines that look like a script: words, numerals with punctuation and signs around them."""
    lines = []
    for _ in range(count):
        bits = []
        for _ in range(rng.randint(1, 5)):
            if rng.random() < 0.4:
                bits.append(arabic(rng.randint(0, 10 ** rng.randint(1, 7))))
            else:
                bits.append(rng.choice(WORDS))
        line = " ".join(bits)
        if rng.random() < 0.5:
            line += rng.choice(PUNCT)
        lines.append(line)
    return lines


# ---------------------------------------------------------------- cardinal

def test_cardinal_is_injective_up_to_three_thousand():
    seen = {}
    for n in range(0, 3001):
        word = cardinal(n)
        assert word not in seen, f"{n} and {seen[word]} both read «{word}»"
        seen[word] = n


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cardinal_is_clean_for_generated_numbers(seed):
    rng = random.Random(seed)
    for n in sample_numbers(rng):
        word = cardinal(n)
        assert not any(ch.isdigit() for ch in word), (n, word)
        assert word == word.strip(), (n, word)
        assert "  " not in word, (n, word)
        assert " و " not in word, (n, word)        # parts join with a single waw, « و»
        assert all(part for part in word.split(" و")), (n, word)   # no empty part


def test_cardinal_never_repeats_a_part():
    for n in [1001, 2002, 3000003, 1000001]:
        parts = cardinal(n).split(" و")
        assert len(parts) == len(set(parts)), (n, parts)


# ---------------------------------------------------------------- normalize

@pytest.mark.parametrize("seed", [4, 5, 6])
def test_normalize_never_leaves_a_digit(seed):
    rng = random.Random(seed)
    for line in corpus(rng):
        out = normalize(line)
        assert not any(ch.isdigit() for ch in out), (line, out)


@pytest.mark.parametrize("seed", [7, 8])
def test_normalize_is_idempotent(seed):
    rng = random.Random(seed)
    for line in corpus(rng):
        once = normalize(line)
        assert normalize(once) == once, (line, once, normalize(once))


@pytest.mark.parametrize("seed", [9, 10])
def test_normalize_leaves_no_stray_spacing(seed):
    rng = random.Random(seed)
    for line in corpus(rng):
        out = normalize(line)
        assert "  " not in out, (line, out)
        assert out == out.strip(), (line, out)


@pytest.mark.parametrize("seed", [11, 12])
def test_a_number_reads_the_same_with_words_around_it(seed):
    rng = random.Random(seed)
    for n in sample_numbers(rng, 40):
        alone = normalize(arabic(n))
        wrapped = normalize(f"وقال إن {arabic(n)} واحد")
        assert alone in wrapped, (n, alone, wrapped)


def test_a_numeral_with_a_sign_keeps_the_sign():
    for sign in SIGNS:
        if not sign:
            continue
        assert "في المية" in normalize("٤٢" + sign)


# ---------------------------------------------------------------- the cut

@pytest.mark.parametrize("seed", [13, 14])
def test_every_numeral_is_cut_out_exactly_once(seed):
    rng = random.Random(seed)
    numeral = re.compile(r"[-\u2212]?\d[\d.,:/٪%-]*\d(?:\s*[٪%])?|[-\u2212]?\d(?:\s*[٪%])?")
    for line in corpus(rng):
        pieces = split_at_numbers(line)
        found = [m for piece in pieces for m in numeral.findall(piece)]
        expected = numeral.findall(line)
        assert sorted(found) == sorted(expected), (line, pieces)


@pytest.mark.parametrize("seed", [15, 16])
def test_every_piece_has_something_to_say(seed):
    rng = random.Random(seed)
    for line in corpus(rng):
        for piece in split_at_numbers(line):
            assert re.search(r"\w", piece), (line, piece)


@pytest.mark.parametrize("seed", [17, 18])
def test_no_digits_reach_the_engine(seed):
    rng = random.Random(seed)
    for line in corpus(rng, 40):
        eng = StubEngine()
        render_line(eng, line, "stub_male")
        for text in eng.texts:
            assert not any(ch.isdigit() for ch in text), (line, text)


def test_the_cut_is_stable_under_repetition():
    line = "مات ١٨ واحد في سنة ١٩٣١، والساعة ١٢:٣٠."
    first = split_at_numbers(line)
    assert split_at_numbers(line) == first
    assert len(first) == 6
