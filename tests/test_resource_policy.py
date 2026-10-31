"""The heavy-test resource policy in ``tests/conftest.py`` and the CI selection that relies on it.

Policy cases run small inner pytest sessions (``pytester``) with the real root conftest and
the real marker registration from ``pyproject.toml``. A sentinel fixture records whether a
heavy test's fixtures ever ran, standing in for a multi-GB model build or weight download.
The workflow cases execute the actual ``Select suite`` script for each event and the
``Run tests`` script for each suite, with a stub ``uv`` that prints the pytest arguments.
"""

import os
import re
import stat
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
CONFTEST = Path(__file__).resolve().parent / "conftest.py"
WORKFLOW = REPO / ".github" / "workflows" / "tests.yaml"
PYPROJECT = REPO / "pyproject.toml"

HEAVY_REASON = "heavy: ~38 GB RAM; pass --run-heavy to run"
SENTINEL = "allocated"  # written by the sentinel fixture in the inner session

INNER_TESTS = f'''
import pytest


@pytest.fixture
def allocation(request):
    """Stands in for building a full-width model: records every test it ran for."""
    with (request.config.rootpath / "{SENTINEL}").open("a") as record:
        record.write(request.node.nodeid + "\\n")
    return "allocated"


@pytest.mark.slow
@pytest.mark.heavy("~38 GB RAM")
def test_heavy(allocation):
    assert allocation == "allocated"


@pytest.mark.slow
def test_slow():
    pass


def test_small():
    pass


FAMILIES = [
    pytest.param("tiny"),
    pytest.param("full", marks=[pytest.mark.slow, pytest.mark.heavy("full-width family")]),
]


@pytest.fixture(params=FAMILIES)
def family(request, allocation):
    return request.param


def test_family(family):
    assert family == "tiny"  # the full-width case must never reach this body without opt-in
'''


def _markers() -> list[str]:
    options = tomllib.loads(PYPROJECT.read_text())["tool"]["pytest"]["ini_options"]
    assert "--strict-markers" in options["addopts"], "the repository must reject unregistered markers"
    return options["markers"]


@pytest.fixture
def policy(pytester: pytest.Pytester) -> pytest.Pytester:
    """An inner project with the real conftest, the real marker registration and the sentinel tests."""
    pytester.makeconftest(CONFTEST.read_text())
    markers = "\n    ".join(_markers())
    pytester.makeini(f"[pytest]\naddopts = --strict-markers --strict-config\nmarkers =\n    {markers}\n")
    pytester.makepyfile(test_policy=INNER_TESTS)
    return pytester


def _run(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    return pytester.runpytest("-p", "no:cacheprovider", "-v", "-rs", *args)


def _allocated(pytester: pytest.Pytester) -> set[str]:
    """Node ids whose sentinel fixture ran in the inner session."""
    record = pytester.path / SENTINEL
    return set(record.read_text().split()) if record.exists() else set()


TINY, HEAVY, FULL = (
    "test_policy.py::test_family[tiny]",
    "test_policy.py::test_heavy",
    "test_policy.py::test_family[full]",
)


def test_default_run_skips_heavy_before_fixtures_and_says_why(policy):
    result = _run(policy)
    result.assert_outcomes(passed=3, skipped=2)  # small, slow, family[tiny]; heavy, family[full]
    result.stdout.fnmatch_lines(
        ["*heavy tests: skipped (pass --run-heavy*", "*::test_heavy SKIPPED (heavy: ~38 GB RAM*"]
    )
    result.stdout.fnmatch_lines([f"*SKIPPED*{HEAVY_REASON}"])  # -rs prints the untruncated reason
    assert _allocated(policy) == {TINY}, "a heavy test's fixture ran without --run-heavy"


def test_marker_selection_alone_does_not_opt_in(policy):
    result = _run(policy, "-m", "heavy")
    result.assert_outcomes(skipped=2, deselected=3)
    result.stdout.fnmatch_lines([f"*SKIPPED*{HEAVY_REASON}", "*SKIPPED*heavy: full-width family; pass --run-heavy*"])
    assert _allocated(policy) == set()


def test_run_heavy_runs_heavy_tests(policy):
    result = _run(policy, "--run-heavy")
    result.assert_outcomes(passed=4, failed=1)  # family[full] reaches its body and fails its tiny-only assertion
    result.stdout.fnmatch_lines(["*heavy tests: enabled by --run-heavy*", "*test_family?full? FAILED*"])
    assert _allocated(policy) == {TINY, HEAVY, FULL}


def test_run_heavy_composes_with_marker_selection(policy):
    result = _run(policy, "--run-heavy", "-m", "heavy and not slow")
    result.assert_outcomes(deselected=5)  # every heavy case here is also slow
    result = _run(policy, "--run-heavy", "-m", "heavy", "-k", "test_heavy")
    result.assert_outcomes(passed=1, deselected=4)
    assert _allocated(policy) == {HEAVY}


def test_quick_suite_filter_deselects_heavy_and_keeps_small_cases(policy):
    """Marker filtering remains available independently of the CI smoke allowlist."""
    result = policy.runpytest("-p", "no:cacheprovider", "-q", "--collect-only", "-m", "not slow and not integration")
    result.stdout.fnmatch_lines(["test_policy.py::test_small", "test_policy.py::test_family?tiny?"])
    assert "test_heavy" not in result.stdout.str() and "full" not in result.stdout.str()


def test_heavy_mark_without_resource_description_is_rejected(policy):
    policy.makepyfile(test_bare="import pytest\n@pytest.mark.heavy\ndef test_bare():\n    pass\n")
    result = _run(policy, "test_bare.py")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*test_bare.py::test_bare: '@pytest.mark.heavy' needs a resource description*"])


def test_heavy_marker_is_registered_under_strict_markers(policy):
    """Without the registration, ``--strict-markers`` would turn every heavy mark into an error."""
    assert any(marker.startswith("heavy(") for marker in _markers())
    result = _run(policy, "--collect-only", "-q")
    assert result.ret == pytest.ExitCode.OK and "test_heavy" in result.stdout.str()


# ── Workflow selection ───────────────────────────────────────────────────────────

# (event context, expected suite). Context keys are the ``${{ ... }}`` expressions the
# workflow passes to the select step's environment, without the braces.
EVENTS = {
    "push to a dev PR": ({"event_name": "pull_request", "base_ref": "dev", "event.action": "synchronize"}, "fast"),
    "draft PR opened": (
        {"event_name": "pull_request", "base_ref": "dev", "event.action": "opened", "event.pull_request.draft": "true"},
        "fast",
    ),
    "PR opened ready": (
        {
            "event_name": "pull_request",
            "base_ref": "dev",
            "event.action": "opened",
            "event.pull_request.draft": "false",
        },
        "all-cpu",
    ),
    "PR marked ready": (
        {"event_name": "pull_request", "base_ref": "dev", "event.action": "ready_for_review"},
        "all-cpu",
    ),
    "push to a main PR": ({"event_name": "pull_request", "base_ref": "main", "event.action": "synchronize"}, "all-cpu"),
    "push to dev": ({"event_name": "push", "ref": "refs/heads/dev"}, "all-cpu"),
    "push to main": ({"event_name": "push", "ref": "refs/heads/main"}, "all-cpu"),
    "requested all-cpu": ({"event_name": "workflow_dispatch", "inputs.suite": "all-cpu"}, "all-cpu"),
    "requested fast": ({"event_name": "workflow_dispatch", "inputs.suite": "fast"}, "fast"),
}
FAST_FILTER = "-m|not slow and not integration and not heavy|--no-cov"


def _step(job: str, name: str) -> dict:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    (step,) = [step for step in workflow["jobs"][job]["steps"] if step.get("name") == name]
    assert "${{" not in step["run"], "pass event values through env, not into the script"
    return step


def _run_step(tmp_path: Path, step: dict, context: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run ``step`` with its env expressions resolved from ``context`` (unset ones are empty)."""
    env = {**os.environ}
    for name, value in step.get("env", {}).items():
        match = re.fullmatch(r"\$\{\{\s*(?:github\.)?([\w.]+)\s*\}\}", value)
        assert match, value
        env[name] = context.get(match.group(1), "")
    stub = tmp_path / "bin" / "uv"
    stub.parent.mkdir(exist_ok=True)
    stub.write_text('#!/usr/bin/env bash\nprintf "%s|" "$@"\n')
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    env["PATH"] = f"{stub.parent}{os.pathsep}{os.environ['PATH']}"
    env["GITHUB_OUTPUT"] = str(tmp_path / "github_output")
    return subprocess.run(["bash", "-euo", "pipefail", "-c", step["run"]], capture_output=True, text=True, env=env)


def _suite(tmp_path: Path, context: dict[str, str]) -> str:
    completed = _run_step(tmp_path, _step("select", "Select suite"), context)
    assert completed.returncode == 0, completed.stderr
    (line,) = (tmp_path / "github_output").read_text().splitlines()
    return line.removeprefix("suite=")


def _pytest_arguments(tmp_path: Path, suite: str) -> str:
    completed = _run_step(tmp_path, _step("test", "Run tests"), {"needs.select.outputs.suite": suite})
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip().splitlines()[-1]


def _starts_a_run(context: dict[str, str]) -> bool:
    """Whether the workflow's ``on:`` block subscribes to the event ``context`` describes."""
    workflow = yaml.safe_load(WORKFLOW.read_text())
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 reads a bare ``on`` key as True
    trigger = triggers.get(context["event_name"])
    if trigger is None:
        return False
    if context["event_name"] == "push":
        return context["ref"].removeprefix("refs/heads/") in trigger["branches"]
    if context["event_name"] == "pull_request":
        return context["event.action"] in trigger["types"] and context["base_ref"] in trigger.get(
            "branches", [context["base_ref"]]
        )
    return context["inputs.suite"] in trigger["inputs"]["suite"]["options"]


@pytest.mark.parametrize("event", list(EVENTS))
def test_each_event_selects_its_suite(tmp_path, event):
    context, suite = EVENTS[event]
    assert _starts_a_run(context), f"the workflow does not run on: {event}"
    assert _suite(tmp_path, context) == suite


def test_fast_suite_uses_allowlist_and_all_cpu_suite_keeps_full_collection(tmp_path):
    assert _pytest_arguments(tmp_path, "fast") == f"run|pytest|@tests/smoke.txt|{FAST_FILTER}|"
    assert _pytest_arguments(tmp_path, "all-cpu") == "run|pytest|tests/|"


def test_smoke_allowlist_selects_existing_files_or_nodes_not_directories():
    selectors = (REPO / "tests" / "smoke.txt").read_text().splitlines()
    assert selectors and len(selectors) == len(set(selectors))
    for selector in selectors:
        path = Path(selector.split("::", 1)[0])
        assert not path.is_absolute() and path.parts[0] == "tests"
        assert ".." not in path.parts
        assert path.name.startswith("test_") and path.suffix == ".py"
        assert (REPO / path).is_file(), selector


def test_smoke_allowlist_does_not_collect_unlisted_modules(policy):
    policy.makepyfile(test_unlisted="raise AssertionError('unlisted module was imported')")
    manifest = policy.path / "smoke.txt"
    manifest.write_text("test_policy.py::test_small\n")
    result = _run(policy, f"@{manifest}")
    result.assert_outcomes(passed=1)
    assert _allocated(policy) == set()


def test_an_unknown_suite_fails_the_run(tmp_path):
    completed = _run_step(tmp_path, _step("test", "Run tests"), {"needs.select.outputs.suite": "everything"})
    assert completed.returncode == 1
    assert "Unknown suite 'everything'" in completed.stderr
