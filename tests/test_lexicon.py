"""The pronunciation lexicon: whole words only, nothing else touched."""
import pytest

from masry_voice import lexicon


def test_the_default_file_loads_and_is_a_table():
    table = lexicon.load()
    assert isinstance(table, dict)
    assert table.get("ميت") == "مَيِّت"


def test_the_default_file_keeps_its_diacritics():
    # the whole point of the entry: the marks force the reading
    assert any("\u064e" in value or "\u0651" in value for value in lexicon.load().values())


def test_whole_words_only():
    table = {"ميت": "مَيِّت"}
    assert lexicon.apply("مش ميت", table) == "مش مَيِّت"
    assert lexicon.apply("ميتافيزيقا", table) == "ميتافيزيقا"
    assert lexicon.apply("ميتة", table) == "ميتة"


def test_a_word_at_the_start_and_at_the_end():
    table = {"ميت": "مَيِّت"}
    assert lexicon.apply("ميت في الشارع", table) == "مَيِّت في الشارع"
    assert lexicon.apply("الراجل ميت", table) == "الراجل مَيِّت"


def test_punctuation_around_the_word_does_not_block_it():
    table = {"ميت": "مَيِّت"}
    assert lexicon.apply("«ميت»", table) == "«مَيِّت»"
    assert lexicon.apply("ميت،", table) == "مَيِّت،"
    assert lexicon.apply("(ميت)", table) == "(مَيِّت)"


def test_every_occurrence_is_replaced():
    table = {"ميت": "مَيِّت"}
    assert lexicon.apply("ميت و ميت و ميت", table).count("مَيِّت") == 3


def test_no_key_means_no_change():
    assert lexicon.apply("كلام عادي", {"ميت": "مَيِّت"}) == "كلام عادي"
    assert lexicon.apply("كلام عادي", {}) == "كلام عادي"
    assert lexicon.apply("كلام عادي", None) == "كلام عادي"


def test_applying_twice_changes_nothing_more():
    table = lexicon.load()
    once = lexicon.apply("اللي تحت الأرض مش ميت", table)
    assert lexicon.apply(once, table) == once


def test_overlapping_keys_do_not_eat_each_other():
    table = {"ميت": "مَيِّت", "ميتة": "مَيِّتة"}
    assert lexicon.apply("ميت و ميتة", table) == "مَيِّت و مَيِّتة"


def test_keys_are_matched_literally_not_as_a_pattern():
    table = {"a.b": "X"}
    assert lexicon.apply("a.b", table) == "X"
    assert lexicon.apply("axb", table) == "axb"


def test_a_custom_file_is_read(tmp_path):
    path = tmp_path / "lex.tsv"
    path.write_text("# comment\n\nكده\tكِده\n", encoding="utf-8")
    table = lexicon.load(str(path))
    assert table == {"كده": "كِده"}
    assert lexicon.apply("كده تمام", table) == "كِده تمام"


def test_a_malformed_line_is_ignored_not_fatal(tmp_path):
    path = tmp_path / "lex.tsv"
    path.write_text("كده\nكده\tكِده\n\t\n", encoding="utf-8")
    assert lexicon.load(str(path)) == {"كده": "كِده"}


def test_a_missing_file_is_an_empty_table_not_an_error(tmp_path):
    assert lexicon.load(str(tmp_path / "nope.tsv")) == {}
    assert lexicon.load(None) != {}      # None means the default file


def test_latin_keys_work_too():
    assert lexicon.apply("meeting", {"meeting": "ميتينج"}) == "ميتينج"
