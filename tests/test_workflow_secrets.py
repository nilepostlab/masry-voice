"""No workflow may publish the episode text.

An artifact on a public repository is a public download. Five higgs workflows wrote the text from
the TAOON_TEXT secret to `out/seg.txt` and uploaded all of `out/`, and voice-bench wrote the
BENCH_TEXT paragraph to `work/bench.txt` and uploaded all of `work/`: the text the repository is
careful never to commit was published as an artifact instead.
"""
import pathlib
import re

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"

# A secret that holds episode material rather than a credential.
TEXT_SECRETS = ("TAOON_TEXT", "TAOON_TEXT_B", "TAOON_TEXT_C", "BENCH_TEXT")


def workflows():
    for path in sorted(WORKFLOWS.glob("*.yml")):
        yield path, yaml.safe_load(path.read_text(encoding="utf-8"))


def steps(workflow):
    for job in (workflow.get("jobs") or {}).values():
        for step in (job or {}).get("steps") or []:
            yield step or {}


def uploads(workflow):
    for step in steps(workflow):
        uses = step.get("uses") or ""
        if uses.startswith("actions/upload-artifact"):
            yield step.get("with") or {}


def patterns_of(with_):
    raw = str(with_.get("path") or "")
    return [p.strip() for p in raw.splitlines() if p.strip()]


def is_directory_glob(pattern):
    return pattern.endswith("/") or pattern.endswith("/**") or "**" in pattern


def test_a_workflow_that_holds_episode_text_never_uploads_a_directory_of_text():
    """A directory upload takes whatever the step wrote into it, including seg.txt."""
    offenders = []
    for path, workflow in workflows():
        if not any(name in path.read_text(encoding="utf-8") for name in TEXT_SECRETS):
            continue
        for with_ in uploads(workflow):
            patterns = patterns_of(with_)
            excluded = any(p.startswith("!") and p.endswith(".txt") for p in patterns)
            if any(is_directory_glob(p) for p in patterns) and not excluded:
                offenders.append(f"{path.name}: {patterns!r} uploads a directory without a .txt exclusion")
    assert not offenders, "\n".join(offenders)


def test_a_workflow_that_holds_episode_text_uploads_no_txt_at_all():
    """Not a directory, not a named file: nothing ending in .txt leaves a workflow with the text.

    render.yml and scorecard-baseline.yml upload a .txt too, but theirs is a file the repository
    already publishes (the example script, the listening sheet), not episode material.
    """
    offenders = []
    for path, workflow in workflows():
        if not any(name in path.read_text(encoding="utf-8") for name in TEXT_SECRETS):
            continue
        for with_ in uploads(workflow):
            for pattern in patterns_of(with_):
                if pattern.endswith(".txt") and not pattern.startswith("!"):
                    offenders.append(f"{path.name}: {pattern}")
    assert not offenders, "\n".join(offenders)


def test_every_text_exclusion_is_a_glob_upload_artifact_can_read():
    for path, workflow in workflows():
        for with_ in uploads(workflow):
            for pattern in patterns_of(with_):
                if pattern.startswith("!"):
                    assert pattern.endswith(".txt"), f"{path.name}: unexpected exclusion {pattern}"
