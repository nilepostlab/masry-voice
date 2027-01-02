"""The workflows, checked against the scripts they call.

Three of these were broken in ways no test could see: `higgs-long.yml` and `higgs-tashkeel.yml`
called `scripts/higgs_long.py` without the subcommand it requires (and higgs-long also passed
`--minutes` and `--rss`, neither of which exists), and `letters-compare.yml` read
`${{ inputs.ref_url }}` while declaring no inputs at all. Every one of them is a command line,
so a command line is what these tests check: the flag has to be one the script's argparse
accepts, a script that requires a subcommand has to be given one, and an input has to be
declared before it is read.
"""
import ast
import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML is in requirements-lock.txt, which CI installs")

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
FLAG = re.compile(r"(?<![\w-])(--[A-Za-z][\w-]*)")
CALL = re.compile(r"python3?\s+(scripts/[\w_]+\.py)([^|;&\n]*)")


def argparse_shape(script: Path):
    """(flags, subcommands, does it require one) read from the source, without importing it."""
    tree = ast.parse(script.read_text(encoding="utf-8"))
    flags, subs, required = set(), set(), False
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        name = node.func.attr
        if name == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                        and arg.value.startswith("-"):
                    flags.add(arg.value.split("=")[0])
        elif name == "add_parser":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    subs.add(arg.value)
        elif name == "add_subparsers":
            for kw in node.keywords:
                if kw.arg == "required" and isinstance(kw.value, ast.Constant) and kw.value.value:
                    required = True
    return flags, subs, required


def run_commands(workflow: Path):
    """Every shell command in a workflow, with backslash continuations joined."""
    doc = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    for job in (doc.get("jobs") or {}).values():
        for step in job.get("steps") or []:
            body = step.get("run")
            if isinstance(body, str):
                yield body.replace("\\\n", " ")


def test_the_workflows_are_valid_yaml_with_jobs():
    for workflow in WORKFLOWS:
        doc = yaml.safe_load(workflow.read_text(encoding="utf-8"))
        assert isinstance(doc, dict), workflow.name
        assert doc.get("jobs"), f"{workflow.name} has no jobs"


def test_every_script_a_workflow_calls_exists():
    for workflow in WORKFLOWS:
        for body in run_commands(workflow):
            for script, _ in CALL.findall(body):
                assert (ROOT / script).exists(), f"{workflow.name} calls {script}, which is not here"


def test_every_flag_is_one_the_script_accepts():
    for workflow in WORKFLOWS:
        for body in run_commands(workflow):
            for script, rest in CALL.findall(body):
                path = ROOT / script
                if not path.exists():
                    continue
                flags, _, _ = argparse_shape(path)
                if not flags:
                    continue          # a positional script (apply_lexicon.py) has no argparse
                unknown = {f for f in FLAG.findall(rest) if f not in flags}
                assert not unknown, (
                    f"{workflow.name} passes {sorted(unknown)} to {script}, which accepts "
                    f"{sorted(flags)}")


def test_a_script_that_requires_a_subcommand_is_given_one():
    for workflow in WORKFLOWS:
        for body in run_commands(workflow):
            for script, rest in CALL.findall(body):
                path = ROOT / script
                if not path.exists():
                    continue
                _, subs, required = argparse_shape(path)
                if not required:
                    continue
                tokens = [t for t in rest.split() if not t.startswith("-")]
                assert any(t in subs for t in tokens), (
                    f"{workflow.name} calls {script} without a subcommand; it needs one of "
                    f"{sorted(subs)}")


def test_every_input_a_workflow_reads_is_declared():
    for workflow in WORKFLOWS:
        text = workflow.read_text(encoding="utf-8")
        used = set(re.findall(r"inputs\.([A-Za-z0-9_]+)", text))
        if not used:
            continue
        doc = yaml.safe_load(text)
        on = doc.get(True) if True in doc else doc.get("on")
        declared = set()
        if isinstance(on, dict):
            for config in on.values():
                if isinstance(config, dict) and isinstance(config.get("inputs"), dict):
                    declared |= set(config["inputs"])
        assert used <= declared, (
            f"{workflow.name} reads {sorted(used - declared)} but declares {sorted(declared)}")
