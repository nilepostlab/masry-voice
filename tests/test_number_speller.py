"""One number speller, not two.

`scripts/ar_numbers.py` was a second copy of what `masry_voice.text` does, and the copies had
drifted: 289 of the first 1,007 numbers came out spelled differently, and any number of a million
or more raised KeyError (`HUNDREDS[10]`). `word-diff.yml` builds its "expected" text with
`apply_lexicon.py --numbers` and compares it with a transcript of a render, and the render used
the other speller, so every number in that audit showed up as an error the voice never made.

These tests hold the two call sites to the renderer's front end, and hold the crash closed.
"""
import os
import subprocess
import sys
from pathlib import Path

from masry_voice.text import cardinal, normalize

ROOT = Path(__file__).resolve().parents[1]


def run_apply(tmp_path, text: str, numbers: bool = True):
    """apply_lexicon.py with an empty lexicon, so only the number pass is under test."""
    lexicon = tmp_path / "empty.tsv"
    lexicon.write_text("# nothing to replace\n", encoding="utf-8")
    src = tmp_path / "in.txt"
    src.write_text(text, encoding="utf-8")
    out = tmp_path / "out.txt"
    args = [sys.executable, str(ROOT / "scripts" / "apply_lexicon.py"),
            str(lexicon), str(src), str(out)] + (["--numbers"] if numbers else [])
    done = subprocess.run(args, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return out.read_text(encoding="utf-8")


def test_apply_lexicon_numbers_is_the_renderers_own_speller(tmp_path):
    text = "سنة ١٩٣١، وفيها ٣٠٠٠ قنديل و٨٠ و١٣ و١٢:٣٠ و٥٠٪"
    assert run_apply(tmp_path, text).strip() == normalize(text)


def test_a_million_does_not_crash(tmp_path):
    """The old script raised KeyError on anything past 999,999."""
    out = run_apply(tmp_path, "الميزانية ١٠٠٠٠٠٠ جنيه")
    assert out.strip() == normalize("الميزانية ١٠٠٠٠٠٠ جنيه")
    assert "مليون" in out


def test_the_two_spellers_cannot_drift_again():
    """There is one speller now: the script that used to hold the second copy is gone."""
    assert not (ROOT / "scripts" / "ar_numbers.py").exists()
    for name in ("apply_lexicon.py", "higgs_long.py"):
        source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "ar_numbers" not in source.replace("`scripts/ar_numbers.py`", ""), name
        assert "masry_voice.text import normalize" in source, name


def test_the_spelled_numbers_match_the_ones_the_renderer_says(tmp_path):
    """The numbers in an audit's expected text are the numbers in the audio."""
    for n in (13, 80, 400, 1931, 3000, 999_999, 1_000_000):
        text = f"الرقم {n}"
        assert run_apply(tmp_path, text).strip() == f"الرقم {cardinal(n)}", n


def test_a_wrong_number_of_arguments_is_a_message_not_a_traceback():
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "apply_lexicon.py")],
                          capture_output=True, text=True)
    assert done.returncode != 0
    assert "usage:" in (done.stderr + done.stdout)
    assert "Traceback" not in done.stderr
