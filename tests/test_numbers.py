import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from masry_voice.text import normalize, cardinal
from masry_voice.script import split_at_numbers

CASES = [
    ("سنة ١٩٣١", "سنة ألف وتسعمية وواحد وتلاتين"),
    ("سنة 2026", "سنة ألفين وستة وعشرين"),
    ("مات ١٨ واحد", "مات تمنتاشر واحد"),
    ("الساعة ١٢:٣٠", "الساعة اتناشر وتلاتين"),
    ("٢٥ جنيه", "خمسة وعشرين جنيه"),
    ("٥٠٪ من الناس", "خمسين في المية من الناس"),
    ("٣.٥ كيلو", "تلاتة فاصلة خمسة كيلو"),
]

def test_numbers():
    for src, want in CASES:
        assert normalize(src) == want, f"{src!r} -> {normalize(src)!r}, wanted {want!r}"

def test_split_cuts_at_numbers():
    pieces = split_at_numbers("الحكاية بدأت سنة ١٩٣١ في القرية.")
    assert "١٩٣١" in pieces
    assert all(p.strip() for p in pieces)
    assert not any(p.strip() in (".", "،") for p in pieces)

def test_no_punctuation_only_pieces():
    assert split_at_numbers("سنة ١٩٣١.") == ["سنة ", "١٩٣١"]


def test_percent_survives_the_numeral_cut():
    """The renderer cuts at numerals first; the percent sign has to travel with its number."""
    pieces = split_at_numbers("الناس ٥٠٪ مش مصدقين")
    assert "٥٠٪" in pieces, pieces
    assert "في المية" in " ".join(normalize(p) for p in pieces)


def test_a_proclitic_stays_with_its_number():
    """«و١٨» must not be cut into a bare «و» utterance and a number."""
    assert "و١٨" in split_at_numbers("قال و١٨ واحد")
    assert "و٥٠٪" in split_at_numbers("و٥٠٪ من الناس")
    assert split_at_numbers("سنة ١٩٣١.") == ["سنة ", "١٩٣١"]


def test_year_with_miladi_marker_is_not_a_title():
    # «م.» after a year means AD; «م.» before a name means «المهندس»
    assert normalize("سنة ١٩٩٠ م.") == "سنة ألف وتسعمية وتسعين ميلادي"
    assert normalize("م. أحمد جه") == "المهندس أحمد جه"
    assert normalize("سنة ١٩٤٥ ق.م") == "سنة ألف وتسعمية وخمسة وأربعين قبل الميلاد"


def test_digits_glued_to_a_letter_are_still_spoken_out():
    assert normalize("و١٨ واحد") == "وتمنتاشر واحد"
    assert not any(ch.isdigit() for ch in normalize("و١٨"))


def test_long_numbers_are_spoken_out_too():
    out = normalize("١٢٣٤٥٦٧٨٩٠")
    assert not any(ch.isdigit() for ch in out), out


def test_thousands_pluralise_the_egyptian_way():
    assert cardinal(3000) == "تلاتة آلاف"
    assert cardinal(50000) == "خمسين ألف"
    assert cardinal(3000000) == "تلاتة ملايين"
    assert cardinal(50000000) == "خمسين مليون"
    assert cardinal(1931) == "ألف وتسعمية وواحد وتلاتين"
