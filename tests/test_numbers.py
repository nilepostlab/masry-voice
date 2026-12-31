"""The Egyptian number front end.

Every case here is a string a script might actually contain. The table is grouped by the
thing that used to go wrong, so a failure names the category.
"""
import pytest

from masry_voice.text import cardinal, normalize, ordinal, spoken_number

CASES = {
    "units and teens": [
        ("٠", "صفر"), ("١", "واحد"), ("٩", "تسعة"), ("١٠", "عشرة"), ("١١", "حداشر"),
        ("١٢", "اتناشر"), ("١٣", "تلتاشر"), ("١٩", "تسعتاشر"),
    ],
    "tens and hundreds": [
        ("٢٠", "عشرين"), ("٢١", "واحد وعشرين"), ("٩٩", "تسعة وتسعين"),
        ("١٠٠", "مية"), ("١٠١", "مية وواحد"), ("٢٠٠", "ميتين"), ("٣٠٠", "تلتمية"),
        ("٤٠٠", "أربعمية"), ("٥٠٠", "خمسمية"), ("٦٠٠", "ستمية"), ("٧٠٠", "سبعمية"),
        ("٨٠٠", "تمنممية"), ("٩٠٠", "تسعمية"), ("٩٩٩", "تسعمية وتسعة وتسعين"),
    ],
    "thousands": [
        ("١٠٠٠", "ألف"), ("٢٠٠٠", "ألفين"), ("٣٠٠٠", "تلاتة آلاف"), ("١٠٠٠٠", "عشرة آلاف"),
        ("١١٠٠٠", "حداشر ألف"), ("٥٠٠٠٠", "خمسين ألف"), ("١٠٠٠٠٠", "مية ألف"),
        ("٩٩٩٠٠٠", "تسعمية وتسعة وتسعين ألف"), ("١٢٣٤", "ألف وميتين وأربعة وتلاتين"),
    ],
    "millions and billions": [
        ("١٠٠٠٠٠٠", "مليون"), ("٢٠٠٠٠٠٠", "مليونين"), ("٣٠٠٠٠٠٠", "تلاتة ملايين"),
        ("١١٠٠٠٠٠", "مليون ومية ألف"), ("١٠٠٠٠٠٠٠", "عشرة ملايين"), ("١٠٠٠٠٠٠٠٠", "مية مليون"),
        ("١٠٠٠٠٠٠٠٠٠", "مليار"), ("٢٠٠٠٠٠٠٠٠٠", "مليارين"), ("٣٠٠٠٠٠٠٠٠٠", "تلاتة مليار"),
    ],
    "years": [
        ("سنة ١٩٣١", "سنة ألف وتسعمية وواحد وتلاتين"),
        ("سنة 2026", "سنة ألفين وستة وعشرين"),
        ("سنة ١٩٩٠ م.", "سنة ألف وتسعمية وتسعين ميلادي"),
        ("سنة ١٩٤٥ ق.م", "سنة ألف وتسعمية وخمسة وأربعين قبل الميلاد"),
        ("سنة ١٩٩٠م", "سنة ألف وتسعمية وتسعين ميلادي"),
    ],
    "decimals": [
        ("٣.٥", "تلاتة فاصلة خمسة"), ("٠.٥", "صفر فاصلة خمسة"),
        ("١٢.٧٥", "اتناشر فاصلة سبعة خمسة"), ("3,5", "تلاتة فاصلة خمسة"),
    ],
    "percentages": [
        ("٥٠٪", "خمسين في المية"), ("50%", "خمسين في المية"), ("٣٪", "تلاتة في المية"),
        ("٣.٥٪", "تلاتة فاصلة خمسة في المية"), ("٥٠ ٪", "خمسين في المية"),
    ],
    "ranges": [
        ("٣-٥ أيام", "تلاتة إلى خمسة أيام"),
        ("١٠-١٥ دقيقة", "عشرة إلى خمستاشر دقيقة"),
        ("١٩٣١-١٩٤٥", "ألف وتسعمية وواحد وتلاتين إلى ألف وتسعمية وخمسة وأربعين"),
        ("٣ - ٥", "تلاتة إلى خمسة"),
        ("٥-١٠٪", "خمسة إلى عشرة في المية"),
    ],
    "dates": [
        ("١٢/٥/١٩٣١", "الاتناشر من الخامس سنة ألف وتسعمية وواحد وتلاتين"),
        ("١٢-٥-١٩٣١", "الاتناشر من الخامس سنة ألف وتسعمية وواحد وتلاتين"),
        ("١٢/٥", "الاتناشر من الخامس"),
        ("١/١/٢٠٢٦", "الأول من الأول سنة ألفين وستة وعشرين"),
    ],
    "times": [
        ("١٢:٣٠", "اتناشر وتلاتين"), ("١٢:٠٥", "اتناشر وخمسة"),
        ("٠٠:٣٠", "صفر وتلاتين"), ("٢٤:٠٠", "أربعة وعشرين"),
    ],
    "negative numbers": [
        ("-٥", "سالب خمسة"), ("−٥", "سالب خمسة"),
        ("من -٥ جنيه", "من سالب خمسة جنيه"), ("-١٢٣", "سالب مية وتلاتة وعشرين"),
    ],
    "numbers glued to a letter": [
        ("و١٨ واحد", "وتمنتاشر واحد"), ("و٢٠٢٦", "وألفين وستة وعشرين"),
        ("بـ٣", "بـتلاتة"), ("والـ٣", "والـتلاتة"), ("و ١٨", "و تمنتاشر"),
        ("الفصل٥", "الفصلخمسة"),
    ],
    "next to punctuation": [
        ("١٨،", "تمنتاشر،"), ("١٩٣١.", "ألف وتسعمية وواحد وتلاتين."),
        ("(١٨)", "(تمنتاشر)"), ("«١٨»", "«تمنتاشر»"), ("١٨!", "تمنتاشر!"),
        ("١٨؟", "تمنتاشر؟"),
    ],
    "latin digits": [
        ("سنة 1931", "سنة ألف وتسعمية وواحد وتلاتين"),
        ("18 واحد", "تمنتاشر واحد"),
        ("3.5 كيلو", "تلاتة فاصلة خمسة كيلو"),
    ],
    "long numbers": [
        ("١٢٣٤٥٦٧٨٩٠", "مليار وميتين وأربعة وتلاتين مليون وخمسمية وسبعة وستين ألف "
                        "وتمنممية وتسعين"),
    ],
    "no digits": [
        ("لا أرقام هنا", "لا أرقام هنا"), ("", ""),
    ],
}

FLAT = [(category, src, want) for category, rows in CASES.items() for src, want in rows]


@pytest.mark.parametrize("category,src,want", FLAT, ids=[f"{c}: {s}" for c, s, _ in FLAT])
def test_normalize_table(category, src, want):
    assert normalize(src) == want


@pytest.mark.parametrize("category,src,want", FLAT, ids=[f"{c}: {s}" for c, s, _ in FLAT])
def test_no_digits_survive(category, src, want):
    out = normalize(src)
    assert not any(ch.isdigit() for ch in out), f"{src!r} left digits: {out!r}"


def test_ordinals():
    assert [ordinal(n) for n in range(1, 13)] == [
        "الأول", "التاني", "التالت", "الرابع", "الخامس", "السادس", "السابع", "التامن",
        "التاسع", "العاشر", "الحادي عشر", "الاتناشر"]
    # beyond twelve the front end falls back to "ال" + cardinal: documented, not ideal
    assert ordinal(13) == "التلتاشر"


def test_cardinal_duals():
    assert cardinal(2) == "اتنين"
    assert cardinal(200) == "ميتين"
    assert cardinal(2000) == "ألفين"
    assert cardinal(2000000) == "مليونين"


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8, 9, 10])
def test_three_to_ten_take_the_plural(n):
    assert cardinal(n * 1000).endswith("آلاف")
    assert cardinal(n * 1000000).endswith("ملايين")


@pytest.mark.parametrize("n", [11, 20, 50, 99, 100, 999])
def test_eleven_and_up_take_the_singular(n):
    assert cardinal(n * 1000).endswith(" ألف")
    assert cardinal(n * 1000000).endswith(" مليون")


def test_spoken_number_is_exported_for_the_other_rules():
    assert spoken_number("3") == "تلاتة"
    assert spoken_number("3.5") == "تلاتة فاصلة خمسة"
    assert spoken_number("3,5") == "تلاتة فاصلة خمسة"


def test_fraction_is_read_as_a_date_and_that_is_a_known_limit():
    # "3/4" is ambiguous: a date (3 May) or three quarters. The front end reads a date.
    # A script that means three quarters has to write it out.
    assert normalize("٣/٤ كيلو") == "التالت من الرابع كيلو"


def test_two_digit_years_are_not_expanded():
    # "12/5/31" is read as the year thirty-one, not nineteen thirty-one. Documented limit.
    assert normalize("١٢/٥/٣١").endswith("سنة واحد وتلاتين")


# --------------------------------------------------- past the old twelve-digit ceiling
def test_a_thirteen_digit_number_is_spoken_not_left_as_digits():
    # it used to be handed to the model as «1234567890123», which is the one thing this front end
    # exists to prevent, and normalize stopped being idempotent once the AD rule saw those digits
    assert normalize("١٢٣٤٥٦٧٨٩٠١٢٣") == (
        "تريليون وميتين وأربعة وتلاتين مليار وخمسمية وسبعة وستين مليون "
        "وتمنممية وتسعين ألف ومية وتلاتة وعشرين")


def test_a_fraction_or_a_percent_after_a_huge_number_is_not_a_crash():
    # was KeyError: 1200 from _under1000, raised out of normalize and straight through the CLI
    assert normalize("١٢٣٤٥٦٧٨٩٠١٢٣.٥").endswith("فاصلة خمسة")
    assert normalize("١٢٣٤٥٦٧٨٩٠١٢٣٪").endswith("في المية")


def test_cardinal_has_no_ceiling():
    assert cardinal(10 ** 12) == "تريليون"
    assert cardinal(10 ** 15) == "ألف تريليون"
    assert cardinal(10 ** 18) == "مليون تريليون"
    for n in (10 ** 12 - 1, 10 ** 13, 10 ** 15 - 1, 2 * 10 ** 15):
        word = cardinal(n)
        assert word and not any(ch.isdigit() for ch in word), (n, word)


def test_a_run_too_long_to_be_a_quantity_is_read_digit_by_digit():
    out = normalize("١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦٧٨٩٠")
    assert not any(ch.isdigit() for ch in out)
    assert out.startswith("واحد اتنين تلاتة")


def test_grouped_thousands_are_one_number_not_a_decimal():
    # was «واحد فاصلة اتنين تلاتة أربعة,خمسمية وسبعة وستين»
    assert normalize("1,234,567") == "مليون وميتين وأربعة وتلاتين ألف وخمسمية وسبعة وستين"
    assert normalize("3,000,000 جنيه") == "تلاتة ملايين جنيه"
    assert normalize("١٬٢٣٤") == "ألف وميتين وأربعة وتلاتين"       # the Arabic separator
    assert normalize("1,000.5") == "ألف فاصلة خمسة"
    assert normalize("3,5") == "تلاتة فاصلة خمسة"                   # two digits is still a decimal


def test_no_input_in_the_digit_and_separator_soup_crashes_or_leaves_a_digit():
    # the systematic grid that found the KeyError: every number, every separator, every tail
    for head in ("0", "5", "12", "1234", "1234567890123", "999999999999999"):
        for sep in ("", ".", ",", ":", "/", "-", "%", "٪"):
            for tail in ("", "5", "05", "123", "1234567"):
                src = head + sep + tail
                out = normalize(src)
                assert not any(ch.isdigit() for ch in out), (src, out)


# --------------------------------------------------- a zero in front means an id, not a quantity
def test_a_number_that_starts_with_a_zero_is_read_digit_by_digit():
    # was «اتناشر» for a code and «مليار واتناشر مليون…» for a mobile number: the leading zero was
    # stripped and the rest spoken as a cardinal, which is never what a phone number or a code means
    assert normalize("٠١٢") == "صفر واحد اتنين"
    assert normalize("اتصل على ٠١٠١٢٣٤٥٦٧٨") == (
        "اتصل على صفر واحد صفر واحد اتنين تلاتة أربعة خمسة ستة سبعة تمانية")
    assert normalize("٠٠٧") == "صفر صفر سبعة"


def test_a_single_zero_is_still_zero_and_a_decimal_is_still_a_decimal():
    assert normalize("٠") == "صفر"
    assert normalize("٠.٥") == "صفر فاصلة خمسة"
    assert normalize("٥:٠٥") == "خمسة وخمسة"        # a time keeps its own rule
