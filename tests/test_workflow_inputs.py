"""Every input a workflow declares has to be read, and a matrix has to come from the text.

higgs-chunks declared a `chunks` input that nothing read and a matrix pinned to [0..9]: a
74-minute episode rendered its first five minutes and the merge called it an episode. The same
shape is a silent truncation wherever it appears, so these two rules are checked on every file.
"""
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"


def workflows():
    for path in sorted(WORKFLOWS.glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        yield path, yaml.safe_load(text), text


def inputs_of(workflow):
    # PyYAML reads the bare key `on` as True, which is why it is looked up both ways.
    on = workflow.get("on") or workflow.get(True) or {}
    if not isinstance(on, dict):
        return {}
    dispatch = on.get("workflow_dispatch") or {}
    if not isinstance(dispatch, dict):
        return {}
    return dispatch.get("inputs") or {}


def test_every_declared_input_is_read_somewhere():
    offenders = []
    for path, workflow, text in workflows():
        for name in inputs_of(workflow):
            if text.count(name) < 2:  # the declaration itself is the first
                offenders.append(f"{path.name}: input {name!r} is declared and never read")
    assert not offenders, "\n".join(offenders)


def test_no_matrix_is_a_hand_written_list_of_work():
    """index and slice matrices must be computed; a literal list silently truncates the episode."""
    offenders = []
    for path, workflow, _ in workflows():
        for job_name, job in (workflow.get("jobs") or {}).items():
            matrix = ((job or {}).get("strategy") or {}).get("matrix") or {}
            for key in ("index", "slice", "shard"):
                value = matrix.get(key)
                if isinstance(value, list) and len(value) > 1:
                    offenders.append(f"{path.name}: job {job_name} matrix {key} is a literal list of {len(value)}")
    assert not offenders, "\n".join(offenders)


def test_the_chunk_merge_refuses_a_short_episode():
    text = (WORKFLOWS / "higgs-chunks.yml").read_text(encoding="utf-8")
    assert 'expected = json.load(open("artifacts/chunk-0/count.json"))["chunks"]' in text
    assert "refusing to publish a partial episode" in text
