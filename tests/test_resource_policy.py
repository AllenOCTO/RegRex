"""The heavy-test resource policy in ``tests/conftest.py`` and the CI selection that relies on it.

Policy cases run small inner pytest sessions (``pytester``) with the real root conftest and
the real marker registration from ``pyproject.toml``. A sentinel fixture records whether a
heavy test's fixtures ever ran, standing in for a multi-GB model build or weight download.
The workflow case executes the actual ``Run tests`` script for each branch context with a
stub ``uv`` that prints the pytest arguments.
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
    """The dev-PR filter: the heavy cases are also ``slow``, and the small family stays selected."""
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

CONTEXTS = {
    "dev PR": {"event_name": "pull_request", "ref": "refs/pull/1/merge", "base_ref": "dev"},
    "main PR": {"event_name": "pull_request", "ref": "refs/pull/1/merge", "base_ref": "main"},
    "main push": {"event_name": "push", "ref": "refs/heads/main", "base_ref": ""},
}
QUICK_FILTER = "-m|not slow and not integration|--cov-fail-under=0"


def _run_tests_script() -> str:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    (step,) = [step for step in workflow["jobs"]["test"]["steps"] if step.get("name") == "Run tests"]
    return step["run"]


def _pytest_arguments(tmp_path: Path, context: dict[str, str]) -> str:
    """Run the workflow step's shell for ``context``; a stub ``uv`` prints the pytest arguments."""

    def substitute(match: re.Match[str]) -> str:
        return context[match.group(1)]  # KeyError: an expression the contexts do not model

    script = re.sub(r"\$\{\{\s*github\.(\w+)\s*\}\}", substitute, _run_tests_script())
    assert "${{" not in script
    stub = tmp_path / "bin" / "uv"
    stub.parent.mkdir(exist_ok=True)
    stub.write_text('#!/usr/bin/env bash\nprintf "%s|" "$@"\n')
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    env = {**os.environ, "PATH": f"{stub.parent}{os.pathsep}{os.environ['PATH']}"}
    completed = subprocess.run(["bash", "-euo", "pipefail", "-c", script], capture_output=True, text=True, env=env)
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("context", list(CONTEXTS))
def test_no_workflow_context_passes_the_heavy_opt_in(tmp_path, context):
    arguments = _pytest_arguments(tmp_path, CONTEXTS[context])
    assert arguments.startswith("run|pytest|tests/|")
    assert "--run-heavy" not in arguments


def test_quick_suite_only_on_pull_requests_not_targeting_main(tmp_path):
    assert _pytest_arguments(tmp_path, CONTEXTS["dev PR"]).endswith(f"|{QUICK_FILTER}|")
    for context in ("main PR", "main push"):
        assert _pytest_arguments(tmp_path, CONTEXTS[context]) == "run|pytest|tests/|", context
