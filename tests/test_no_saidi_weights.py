"""The Saidi dataset is training-only, and that promise is checked, not remembered.

MrEzzat/saidi-dialect-speech has no licence: its ATTRIBUTION.md leaves the holder, the year and
the grant blank. The owner accepted it under a narrower scope than a licence would have given —
fit a model, never redistribute. No clip, transcript or waveform derived from it may be committed
or published, so this test fails the day one is.
"""
import pathlib
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"

# Anything that would carry Saidi audio, a transcript of it, or a model fitted on it.
FORBIDDEN_SUFFIXES = (".wav", ".mp3", ".flac", ".m4a", ".txt", ".tsv", ".pt", ".pth",
                      ".safetensors", ".bin", ".ckpt")


# Two files carry the name and are not dataset material: the pointer kept so an old link does not
# break, and the rule-generated dialect layer. Both are our own text.
ALLOWED = {"lexicon/saidi-arz.tsv", "lexicon/dialects/saidi.tsv"}


def saidi_files():
    for path in ROOT.rglob("*"):
        if ".git" in path.parts or not path.is_file():
            continue
        if "saidi" not in path.name.lower():
            continue
        yield path


def test_no_saidi_audio_transcript_or_checkpoint_is_committed():
    offenders = []
    for path in saidi_files():
        rel = str(path.relative_to(ROOT))
        if rel in ALLOWED:
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            offenders.append(rel)
    assert not offenders, "Saidi material is training-only:\n" + "\n".join(offenders)


def test_no_workflow_publishes_a_saidi_path():
    offenders = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job in (workflow.get("jobs") or {}).values():
            for step in (job or {}).get("steps") or []:
                uses = (step or {}).get("uses") or ""
                if not uses.startswith("actions/upload-artifact"):
                    continue
                raw = str(((step or {}).get("with") or {}).get("path") or "")
                if "saidi" in raw.lower():
                    offenders.append(f"{path.name}: uploads {raw!r}")
    assert not offenders, "\n".join(offenders)


def test_the_notice_says_so():
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "MrEzzat/saidi-dialect-speech" in notice
    assert "training only" in notice.lower()
