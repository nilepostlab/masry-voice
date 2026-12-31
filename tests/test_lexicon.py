import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from masry_voice import lexicon

def test_lexicon_loads_and_rewrites_whole_words_only():
    table = {"ميت": "مَيِّت"}
    assert lexicon.apply("مش ميت", table) == "مش مَيِّت"
    # must not touch a longer word that merely contains it
    assert lexicon.apply("ميتافيزيقا", table) == "ميتافيزيقا"

def test_default_lexicon_file_is_readable():
    table = lexicon.load()
    assert isinstance(table, dict)
