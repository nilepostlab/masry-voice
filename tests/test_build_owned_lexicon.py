"""The owned layer's build: the marks it writes, and what it refuses to write.

The script needs the reference (the forked arz espeak-ng) to run end to end, so what is tested
here is the part that decides: given a word and the reference's IPA, which marks go where. The
end-to-end check is `scripts/build_owned_lexicon.py` itself, and the file it wrote is what
`tests/test_lexicon_layers.py` reads.
"""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MARKS = set("\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670\u0653\u0654\u0655\u0640")


def build():
    path = ROOT / "scripts" / "build_owned_lexicon.py"
    spec = importlib.util.spec_from_file_location("build_owned_lexicon", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


B = build()


@pytest.mark.parametrize("word,ipa,expected", [
    ("كتاب", "k|i|t|ˈaː|b", "كِتَاب"),
    ("قبر", "ʔ|ˈa|b|r", "قَبْر"),
    ("حاجات", "ħ|a|ɡ|ˈaː|t", "حَاجَات"),
    ("ساعة", "s|ˈaː|ʕ|a", "سَاعَة"),
])
def test_the_marks_follow_the_reference(word, ipa, expected):
    assert B.diacritize(word, ipa) == expected


def test_the_article_carries_no_vowel():
    """docs/lexicon.md: a vowel on the lam makes the engine say an extra syllable."""
    out = B.diacritize("الغسالة", "ʔ|i|l|ɣ|a|s|s|ˈaː|l|a")
    assert out.startswith("ال") and not (set(out[1]) & MARKS)
    assert out[2] == "غ" and "\u064E" in out[2:4]


def test_a_preposition_keeps_its_vowel_and_the_article_does_not():
    out = B.diacritize("بالصدفة", "b|i|l|sˤ|ˈu|d|f|a")
    assert out.startswith("بِال")


def test_a_final_ta_marbuta_takes_no_mark():
    out = B.diacritize("مدرسة", "m|a|d|r|ˈa|s|a")
    assert out.endswith("ة")


def test_the_marks_are_the_only_thing_added():
    """Strip the marks and the word comes back: a reading is not a rewrite."""
    for word, ipa in [("اتحركتش", "i|t|ħ|a|r|r|ˈa|k|t|i|ʃ"),
                      ("الطرقة", "e|tˤ|tˤ|ˈo|r|ʔ|ɑ")]:
        out = B.diacritize(word, ipa)
        assert "".join(c for c in out if c not in MARKS) == word


def test_a_word_with_no_reference_reading_is_not_given_marks():
    assert B.diacritize("كلمة", "") == "كلمة"
