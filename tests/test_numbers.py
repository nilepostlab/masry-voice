import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from masry_voice.text import normalize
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
