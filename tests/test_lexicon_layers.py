"""The Egyptian dictionary: what a line means, and that the layers stay in their order."""
import re
import unicodedata

import pytest

from masry_voice import lexicon, paths

DIACRITICS = set("\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670\u0653\u0654\u0655\u0640")
ALEF = "أإآٱ"
# the substitutions Egyptian writing already makes between the script and the spoken spelling
SUBST = str.maketrans({"ذ": "د", "ث": "ت", "ة": "ه", "ى": "ي"})


def bare(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFC", text) if c not in DIACRITICS)


def skeleton(text: str) -> str:
    """A word with its marks, its vowel carriers and its dialect spelling stripped."""
    out = bare(text).translate(SUBST)
    for c in ALEF:
        out = out.replace(c, "ا")
    return "".join(c for c in out if c not in "اوي ")


def entries(path):
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        yield parts[0], parts[1], (parts[2] if len(parts) > 2 else "")


def test_every_layer_is_there_and_parses():
    for name in lexicon.LAYERS:
        found = paths.find("lexicon", name)
        assert found and found.exists(), name
        assert list(entries(found)), name


def test_the_merged_table_is_the_union_of_the_layers():
    merged = lexicon.load()
    total = sum(len(list(entries(paths.find("lexicon", n)))) for n in lexicon.LAYERS)
    assert len(merged) > max(len(list(entries(paths.find("lexicon", n)))) for n in lexicon.LAYERS)
    assert len(merged) <= total


def test_a_measured_entry_beats_a_broad_list():
    # eg.tsv is verified against the phonemiser; nothing later may quietly overrule it
    assert lexicon.load()["ميت"] == "مَيِّت"


def test_an_explicit_file_replaces_the_whole_stack(tmp_path):
    path = tmp_path / "one.tsv"
    path.write_text("كده\tكِدَه\n", encoding="utf-8")
    assert lexicon.load(str(path)) == {"كده": "كِدَه"}


@pytest.mark.parametrize("name", ["eg.tsv", "tashkeel-eg.tsv", "eg-pron.tsv"])
def test_a_line_is_a_word_and_its_spoken_spelling(name):
    for written, spoken, alt in entries(paths.find("lexicon", name)):
        assert written and spoken, (name, written)
        assert not (set(written) & DIACRITICS), f"{name}: the key carries marks: {written}"
        assert set(spoken) & DIACRITICS, f"{name}: the value carries none: {written} {spoken}"
        if alt:
            assert set(alt) & DIACRITICS, f"{name}: an alternative with no marks: {written} {alt}"


def _is_subsequence(short: str, long: str) -> bool:
    it = iter(long)
    return all(c in it for c in short)


def test_the_spoken_form_is_the_same_word_not_a_translation():
    """A spoken spelling may drop a letter the dialect does not say (علشان -> عشن, مساء -> مسا).

    It may not become a different word: no Egyptian line is spelled as its Fusha equivalent, and
    no Fusha line as its Egyptian one. Two dropped letters is the most any entry here takes.
    """
    bad = []
    for written, spoken, _ in entries(paths.find("lexicon", "eg-pron.tsv")):
        k, v = skeleton(written), skeleton(spoken)
        if k == v:
            continue
        if len(k) - len(v) in (1, 2) and _is_subsequence(v, k):
            continue
        bad.append((written, spoken))
    assert not bad, f"the value is not the same word: {bad[:5]}"


def test_no_word_is_listed_twice_in_the_egyptian_dictionary():
    seen, dup = set(), []
    for written, _, _ in entries(paths.find("lexicon", "eg-pron.tsv")):
        if written in seen:
            dup.append(written)
        seen.add(written)
    assert not dup, dup


def test_the_dictionary_holds_no_personal_data():
    # a pronunciation list needs words, not addresses, numbers or handles
    for written, spoken, alt in entries(paths.find("lexicon", "eg-pron.tsv")):
        for field in (written, spoken, alt):
            assert "@" not in field and not re.search(r"\d", field), field
            assert not re.search(r"[A-Za-z]", field), field


def test_the_single_pass_matcher_agrees_with_one_regex_per_word():
    table = {"ميت": "مَيِّت", "ميتة": "مَيِّتة", "اللي": "اللِّي", "لي": "لِيَّ", "a.b": "X"}
    text = "ميت و ميتة و اللي و لي و a.b و axb، واللي مش ميت"
    one_by_one = text
    for written, spoken in table.items():
        one_by_one = re.sub(r"(?<![" + lexicon.LETTERS + r"])" + re.escape(written)
                            + r"(?![" + lexicon.LETTERS + r"])",
                            spoken, one_by_one)
    assert lexicon.apply(text, table) == one_by_one


def test_the_merged_table_is_applied_by_default():
    from masry_voice.render import render_line

    class Echo:
        def speak(self, text, voice, speed=1.0):
            import numpy as np
            self.said = getattr(self, "said", []) + [text]
            return np.zeros(2400, dtype=np.float32)

    engine = Echo()
    render_line(engine, "الراجل قال", "narrator", lexicon=lexicon.load())
    assert "الرَّاجِل" in engine.said[0]


def test_unverified_candidates_stay_out_of_the_default_lexicon():
    """A reading no reference confirmed must never arrive in a run by accident."""
    default = lexicon.load()
    with_candidates = lexicon.load(include_unverified=True)
    candidates = lexicon._read(str(paths.find("lexicon", lexicon.UNVERIFIED)))
    assert candidates, "the candidate file should carry the readings that have no reference"
    assert not set(candidates) & set(default), "a candidate leaked into the default stack"
    assert set(candidates) <= set(with_candidates), "asking for candidates should add them all"


def test_a_confirmed_line_beats_a_candidate_for_the_same_word():
    """Where both files have a word, the verified reading wins."""
    confirmed = lexicon._read(str(paths.find("lexicon", "eg-pron.tsv")))
    candidates = lexicon._read(str(paths.find("lexicon", lexicon.UNVERIFIED)))
    shared = set(confirmed) & set(candidates)
    table = lexicon.load(include_unverified=True)
    for word in shared:
        assert table[word] == confirmed[word]


def test_a_word_that_already_carries_marks_still_finds_its_entry():
    """Text that arrives vocalised must not slip past the dictionary unread."""
    table = lexicon.load()
    word = "كتاب"
    assert word in table, "the dictionary should still carry a plain everyday word"
    spoken = table[word]
    assert lexicon.apply(word, table) == spoken
    marked = "".join(ch + "\u064E" for ch in word)      # a mark after every letter
    assert lexicon.apply(marked, table) == spoken
    assert lexicon.apply(word[0] + "\u0650" + word[1:], table) == spoken
