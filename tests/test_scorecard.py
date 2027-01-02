"""The scorecard number: what counts as an error, and what happens with no ASR."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import scorecard                      # noqa: E402

LINE = "الولد راح البيت"


def test_a_clean_read_has_no_errors():
    assert scorecard.word_errors(LINE, LINE) == (3, 0, 3)


def test_a_word_the_voice_adds_is_an_error():
    # counting only the words we failed to hear scored an appended sentence as perfect
    expected, errors, _ = scorecard.word_errors(LINE, LINE + " و كلام زيادة كتير خالص")
    assert expected == 3
    assert errors == 5


def test_a_missed_word_is_an_error():
    assert scorecard.word_errors(LINE, "الولد راح")[1] == 1


def test_a_wrong_word_is_one_error_not_two():
    assert scorecard.word_errors(LINE, "الولد جري البيت")[1] == 1


def test_the_word_score_says_so_when_there_is_no_asr(tmp_path):
    # it used to reach transcribe(None) and raise AttributeError
    word_list = tmp_path / "words.txt"
    word_list.write_text("ميت\n", encoding="utf-8")
    got = scorecard.word_score(str(tmp_path), str(word_list), None)
    assert got["share"] is None
    assert "no ASR" in got["skipped"]
