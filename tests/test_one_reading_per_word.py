"""Every word resolves to one reading, and the file that loses says so by not carrying it.

The layers disagreed in twelve places. Because load() merges them in a fixed order the render
always used one reading — but the file still carried the other, so reading the data gave a
different answer than running it. The loser is gone now; the order that decides is written down
in docs/lexicon.md.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
LEXICON = ROOT / "lexicon"

STACK = ("eg.tsv", "tashkeel-eg.tsv", "eg-pron.tsv")


def entries(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            parts = line.split("\t")
            if len(parts) >= 2:
                yield parts[0].strip(), parts[1].strip()


def layers():
    for name in STACK:
        yield LEXICON / name
    for path in sorted((LEXICON / "owned").glob("*.tsv")):
        yield path
    for path in sorted((LEXICON / "imported").glob("*.tsv")):
        yield path


def test_no_word_carries_two_different_readings():
    seen: dict[str, tuple[str, str]] = {}
    offenders = []
    for path in layers():
        for word, spoken in entries(path):
            if word in seen and seen[word][0] != spoken:
                offenders.append(f"{word}: {seen[word][0]} in {seen[word][1]}, {spoken} in {path.name}")
            seen.setdefault(word, (spoken, path.name))
    assert not offenders, "\n".join(offenders)


def test_the_rule_is_written_down():
    doc = (ROOT / "docs" / "lexicon.md").read_text(encoding="utf-8")
    assert "one reading per word" in doc.lower()
    assert "lahga-arz.tsv is not edited" in doc or "lahga" in doc.lower()
