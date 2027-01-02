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


def imported_entries():
    """The words that came from someone else's corpus, one file per source."""
    here = paths.find("lexicon", lexicon.LAYERS[0]).parent / "imported"
    if not here.is_dir():
        return []
    out = []
    for path in sorted(here.glob("*.tsv")):
        out.extend(entries(path))
    return out


def owned_entries():
    """The words that came from the show's own scripts, one file per source of text."""
    here = paths.find("lexicon", lexicon.LAYERS[0]).parent / lexicon.OWNED
    out = []
    for path in sorted(here.glob("*.tsv")):
        out.extend(entries(path))
    return out


def test_the_merged_table_is_the_union_of_the_layers():
    merged = lexicon.load()
    total = sum(len(list(entries(paths.find("lexicon", n)))) for n in lexicon.LAYERS)
    plain = len(list(entries(paths.find("lexicon", lexicon.PLAIN))))
    english = len(list(entries(paths.find("lexicon", lexicon.ENGLISH))))
    english += len(list(entries(paths.find("lexicon", lexicon.ENGLISH_HAND))))
    english += len(list(entries(paths.find("lexicon", lexicon.ENGLISH_BRIDGE))))
    imported = len(imported_entries())
    owned = len(owned_entries())
    assert imported > 0, "lexicon/imported/ is where the harvested words live; it is empty"
    assert owned > 0, "lexicon/owned/ is where the show's own words live; it is empty"
    assert len(merged) > max(len(list(entries(paths.find("lexicon", n)))) for n in lexicon.LAYERS)
    assert len(merged) <= total + plain + english + imported + owned


def test_the_owned_layer_is_the_show_s_own_words_and_reads_as_one():
    """Every line is a word and its spoken spelling, written the way the other layers are."""
    lines = owned_entries()
    assert lines, "lexicon/owned/ should hold the words the episodes use"
    for written, spoken, alt in lines:
        assert written and spoken, written
        assert not (set(written) & DIACRITICS), f"the key carries marks: {written}"
        assert set(spoken) & DIACRITICS, f"the value carries none: {written} {spoken}"
        assert not alt, f"the owned layer keeps one reading: {written}"


def test_the_owned_layer_repeats_no_word_from_another_layer():
    """A word another layer already reads is not copied in: the build skips what is known."""
    owned = {w for w, _, _ in owned_entries()}
    elsewhere = set()
    for name in lexicon.LAYERS:
        elsewhere |= {w for w, _, _ in entries(paths.find("lexicon", name))}
    for name in (lexicon.PLAIN, lexicon.ENGLISH, lexicon.UNVERIFIED):
        found = paths.find("lexicon", name)
        if found:
            elsewhere |= {w for w, _, _ in entries(found)}
    elsewhere |= {w for w, _, _ in imported_entries()}
    both = owned & elsewhere
    assert not both, f"{len(both)} owned words are carried twice, e.g. {sorted(both)[:5]}"


def test_the_owned_layer_reaches_the_table():
    table = lexicon.load()
    for word, spoken, _ in owned_entries()[:200]:
        assert table[word] == spoken, word


def test_the_owned_layer_says_whose_words_they_are():
    """The header is the licence claim: these words came from the show's scripts, not a corpus."""
    here = paths.find("lexicon", lexicon.LAYERS[0]).parent / lexicon.OWNED
    header = (here / "episode-scripts.tsv").read_text(encoding="utf-8")[:1500]
    assert "episode scripts" in header
    assert "repository's own licence" in header
    assert "no corpus anyone else licensed" in header


def test_a_plain_line_is_the_word_and_nothing_more():
    """The plain layer records a word the engine should read itself: no mark, no reading."""
    found = paths.find("lexicon", lexicon.PLAIN)
    assert found and found.exists()
    lines = list(entries(found))
    assert lines, "the plain layer should hold the words left to the engine"
    for written, spoken, alt in lines:
        assert written and spoken, written
        assert not (set(written) & DIACRITICS), f"the key carries marks: {written}"
        assert not (set(spoken) & DIACRITICS), f"a plain entry carries marks: {written} {spoken}"
        assert spoken == written, f"a plain entry says something: {written} {spoken}"
        assert not alt, f"a plain entry has an alternative: {written}"


def test_no_word_is_both_vocalised_and_left_plain():
    vocalised = {w for w, _, _ in entries(paths.find("lexicon", "eg-pron.tsv"))}
    plain = {w for w, _, _ in entries(paths.find("lexicon", lexicon.PLAIN))}
    assert not (vocalised & plain), sorted(vocalised & plain)[:5]


def test_the_plain_layer_reaches_the_table_without_overruling_a_reading():
    table = lexicon.load()
    measured = {}
    for name in lexicon.LAYERS:
        for written, spoken, _ in entries(paths.find("lexicon", name)):
            measured.setdefault(written, spoken)
    plain = [w for w, _, _ in entries(paths.find("lexicon", lexicon.PLAIN))]
    assert plain, "the plain layer should not be empty"
    left_to_engine = [w for w in plain if w not in measured]
    assert left_to_engine, "the plain layer should hold words no other layer reads"
    for word in left_to_engine[:200]:
        assert table[word] == word, word
    # a reading from a higher layer always wins over a plain line
    for word in [w for w in plain if w in measured][:50]:
        assert table[word] == measured[word], word
    assert table["ميت"] == "مَيِّت"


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


# --- the marks between the letters, and what the matcher costs to build ---------------------

def test_a_mark_before_a_word_does_not_make_it_that_word():
    # «وَميت» is the word «وميت», not «و» plus «ميت»: the boundary is a letter test, and a mark
    # in front of it is not a boundary
    table = {"ميت": "مَيِّت"}
    assert lexicon.apply("وَميت", table) == "وَميت"
    assert lexicon.apply("و ميت", table) == "و مَيِّت"


def test_a_key_with_a_space_still_matches():
    table = lexicon.load()
    assert lexicon.apply("صباح الخير", table) == table["صباح الخير"]
    assert lexicon.apply("صَبَاح الخير", table) == table["صباح الخير"]


def test_the_matcher_agrees_with_one_regex_per_word():
    """The single pass has to give the same answer as one regex per key, marks included."""
    import re
    table = {"ميت": "مَيِّت", "ميتة": "مَيِّتة", "حاجه": "حَاجَة", "الصورة": "الصُّورَة",
             "صباح الخير": "صَبَاح الخِير", "لي": "لِيَّ", "اللي": "اللِّي"}
    text = ("ميت وميتة، حاجه وحَاجَه، الصورة والصُّورَة، صباح الخير وصَبَاح الخير، "
            "اللي ولي وواللي، ميتو وحاجه.")
    tash = "[%s]*" % lexicon.MARKS
    expected = text
    for key in sorted(table, key=len, reverse=True):
        body = tash.join(re.escape(ch) for ch in key)
        expected = re.sub(lexicon._BOUND_L + "(" + body + ")" + tash + lexicon._BOUND_R,
                          lambda m, v=table[key]: v, expected)
    assert lexicon.apply(text, table) == expected


def test_building_the_matcher_is_cheap():
    """It used to put the marks into the pattern, which cost 1.7 s of regex compile per process.

    A one-line `say` paid that in full. The bound is loose on purpose: the point is that the
    dictionary is nowhere near it, not that a particular machine is fast.
    """
    import time
    table = lexicon.load()
    start = time.perf_counter()
    lexicon.apply("في أول الليل، قعدنا على السطوح", table)
    assert time.perf_counter() - start < 0.6
