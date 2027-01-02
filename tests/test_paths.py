"""Where the data files live: a source checkout, and an installed wheel."""
import os
import sys

import pytest

from masry_voice import assets_build, lexicon, paths


def test_the_checkout_has_both_data_files():
    assert paths.find("lexicon", "eg.tsv")
    assert paths.find("assets", "manifest.json")


def test_a_checkout_is_searched_before_the_installed_share_dir():
    found = list(paths.candidates("lexicon", "eg.tsv"))
    assert found[0] == paths.CHECKOUT / "lexicon" / "eg.tsv"
    assert found[1].name == "eg.tsv"


def test_an_installed_wheel_is_found_through_share(tmp_path, monkeypatch):
    share = tmp_path / "share" / "masry-voice"
    share.mkdir(parents=True)
    (share / "eg.tsv").write_text("كده\tكِده\n", encoding="utf-8")
    monkeypatch.setattr(paths, "SHARE", share)
    monkeypatch.setattr(paths, "CHECKOUT", tmp_path / "nowhere")
    assert paths.find("lexicon", "eg.tsv") == share / "eg.tsv"


def test_find_returns_none_when_nothing_is_there(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "SHARE", tmp_path / "share")
    monkeypatch.setattr(paths, "USER_SHARE", tmp_path / "user-share")
    monkeypatch.setattr(paths, "CHECKOUT", tmp_path / "checkout")
    monkeypatch.chdir(tmp_path)
    assert paths.find("lexicon", "eg.tsv") is None


def test_a_user_install_finds_its_data_files(tmp_path, monkeypatch):
    """`pip install --user` puts the data files in ~/.local/share, not in sys.prefix, so the wheel
    share dir never matched and the lexicon loaded empty with only a line on stderr."""
    share = tmp_path / "user" / "share" / "masry-voice"
    share.mkdir(parents=True)
    (share / "eg.tsv").write_text("كده\tكِده\n", encoding="utf-8")
    monkeypatch.setattr(paths, "SHARE", tmp_path / "prefix-share")
    monkeypatch.setattr(paths, "USER_SHARE", share)
    monkeypatch.setattr(paths, "CHECKOUT", tmp_path / "nowhere")
    monkeypatch.chdir(tmp_path)
    assert paths.find("lexicon", "eg.tsv") == share / "eg.tsv"


def test_a_missing_manifest_is_a_clear_error_not_a_traceback(tmp_path, monkeypatch):
    monkeypatch.setattr(assets_build, "MANIFEST", str(tmp_path / "nope.json"))
    with pytest.raises(SystemExit) as exc:
        assets_build.build_all(str(tmp_path / "out"))
    assert "manifest" in str(exc.value)


def test_a_missing_default_lexicon_says_so_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lexicon, "DEFAULT", str(tmp_path / "nope.tsv"))
    monkeypatch.setattr(lexicon, "_warned", False)
    with pytest.warns(RuntimeWarning, match="missing"):
        assert lexicon.load() == {}
    assert "no pronunciation lexicon" in capsys.readouterr().err
    with pytest.warns(RuntimeWarning, match="missing"):
        lexicon.load()
    assert capsys.readouterr().err == ""       # once, not on every line of a render


def test_an_explicit_missing_lexicon_stays_quiet(tmp_path, capsys):
    assert lexicon.load(str(tmp_path / "nope.tsv")) == {}
    assert capsys.readouterr().err == ""
