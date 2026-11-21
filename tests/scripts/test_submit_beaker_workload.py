"""Tests for scripts/submit_beaker_workload.py."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).parents[2] / "scripts" / "submit_beaker_workload.py"
SPEC = importlib.util.spec_from_file_location("submit_beaker_workload", SCRIPT_PATH)
assert SPEC and SPEC.loader
submit_beaker_workload = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = submit_beaker_workload
SPEC.loader.exec_module(submit_beaker_workload)

COMMON_ARGS = [
    "--commit-sha",
    "a" * 40,
    "--organization",
    "ai1",
    "--workspace",
    "ai1/RegRex-CI",
    "--budget",
    "ai1/octo.ai",
    "--image",
    "ai1-fab/cuda12.8-dev-ubuntu22.04-notorch",
    "--cluster",
    "ai1/octo.ai-aws-g6e",
]


def _config(commit_sha: str = "a" * 40, workload: str = "tutorials", gpu_count: int = 1):
    return submit_beaker_workload.BeakerWorkloadConfig(
        workload=workload,
        repository="AllenOCTO/RegRex",
        commit_sha=commit_sha,
        organization="ai1",
        workspace="ai1/RegRex-CI",
        budget="ai1/octo.ai",
        image="ai1-fab/cuda12.8-dev-ubuntu22.04-notorch",
        clusters=("ai1/octo.ai-aws-g6e",),
        gpu_count=gpu_count,
    )


def _junit(path: Path, cases: list[str]) -> None:
    body = "".join(
        f'<testcase classname="t" name="case{i}" time="0.1">{inner}</testcase>' for i, inner in enumerate(cases)
    )
    path.write_text(f'<?xml version="1.0"?><testsuites><testsuite name="pytest">{body}</testsuite></testsuites>')


def test_tutorials_command_uses_mounted_source_archive() -> None:
    command = submit_beaker_workload.build_task_command(_config())

    assert "tar --extract --file /source/regrex-source.tar" in command
    assert "execute --execution cpu" in command
    assert "MPLBACKEND=module://matplotlib_inline.backend_inline" in command
    assert "--artifacts-dir /output/tutorial-files" in command
    assert "execute --execution gpu" in command
    assert command.index("execute --execution cpu") < command.index("execute --execution gpu")
    assert "REGREX_TUTORIAL_OUTPUT_DIR=/output/tutorial-files" in command
    assert "ENABLE_GIT_REVISION_DATE=false" in command
    assert "uv sync --group docs --group notebooks" in command
    assert "pytest" not in command
    assert "TOKEN" not in command
    assert "git clone" not in command
    assert "github.com" not in command


def test_gpu_tests_command_runs_heavy_pass_serially_after_the_suite() -> None:
    command = submit_beaker_workload.build_task_command(_config(workload="gpu-tests", gpu_count=2))

    assert "tar --extract --file /source/regrex-source.tar" in command
    assert "uv sync --group dev --group s3 --group tf --group crested" in command
    assert command.index("git init --quiet . && git add --all") < command.index("uv sync")
    preflight = command.index("check_gpu_preflight.py --gpu-count 2 --gpu-info-file /output/gpus.txt")
    assert command.index("uv sync") < preflight < command.index("pytest tests/")
    assert "nvidia-smi" not in command
    suite = command.index('pytest tests/ -m "not heavy" -n "$workers" --dist loadscope')
    heavy = command.index("pytest tests/ -m heavy --run-heavy")
    assert suite < heavy
    assert "--junitxml=/output/junit-suite.xml" in command
    assert "--junitxml=/output/junit-heavy.xml" in command
    assert command.count("|| { code=$?;") == 2
    assert command.rstrip().endswith('exit "$status"')
    assert "tutorial_docs.py" not in command
    assert "TOKEN" not in command
    assert "github.com" not in command


def test_gpu_tests_selection_narrows_both_passes() -> None:
    config = replace(
        _config(workload="gpu-tests", gpu_count=2),
        tests=("tests/integration/test_gpu_public_workflows.py", "tests/scripts/test_x.py::test_y[a-b]"),
    )
    command = submit_beaker_workload.build_task_command(config)
    selection = "tests/integration/test_gpu_public_workflows.py 'tests/scripts/test_x.py::test_y[a-b]'"
    assert f'pytest {selection} -m "not heavy"' in command and f"pytest {selection} -m heavy --run-heavy" in command
    assert "pytest tests/ " not in command


@pytest.mark.parametrize(
    ("suite_status", "heavy_status", "expected"),
    [(0, 0, 0), (5, 0, 0), (0, 5, 0), (1, 0, 1), (0, 1, 1), (5, 1, 1), (1, 5, 1), (5, 5, 5)],
)
def test_gpu_tests_command_allows_one_empty_pass_but_not_two(
    tmp_path: Path, suite_status: int, heavy_status: int, expected: int
) -> None:
    """pytest exits 5 when a pass collects nothing, which a heavy-only or ordinary-only `--tests` selection
    does for one of the two marker passes. The command is executed with a stub `uv` that returns the
    given status for each pass and succeeds for everything else (sync, preflight)."""
    if shutil.which("bash") is None:
        pytest.skip("bash is required to execute the task command")
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "uv").write_text(
        "#!/usr/bin/env bash\n"
        '[[ "$2" == pytest ]] || exit 0\n'
        'case " $* " in *" --run-heavy "*) exit "$HEAVY_STATUS" ;; *) exit "$SUITE_STATUS" ;; esac\n'
    )
    (stubs / "uv").chmod(0o755)
    (stubs / "nproc").write_text("#!/usr/bin/env bash\necho 2\n")  # the command's only other Linux-specific tool
    (stubs / "nproc").chmod(0o755)
    output, repo = tmp_path / "output", tmp_path / "repo"
    output.mkdir()
    repo.mkdir()
    command = submit_beaker_workload._gpu_tests_command(2, ("tests/integration/test_x.py",))
    result = subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + command.replace("/output/", f"{output}/")],
        cwd=repo,
        env={
            **os.environ,
            "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
            "SUITE_STATUS": str(suite_status),
            "HEAVY_STATUS": str(heavy_status),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected, result.stderr
    assert ("no test matched the selection" in result.stderr) == (expected == 5), result.stderr
    assert (output / "wall-seconds.txt").is_file()


@pytest.mark.parametrize(
    "tests", [(), ("/abs/test_x.py",), ("../outside/test_x.py",), ("tests/a.py; rm -rf /",), ("tests/a.py::t[$x]",)]
)
def test_gpu_tests_selection_rejects_unsafe_selectors(tests: tuple[str, ...]) -> None:
    config = replace(_config(workload="gpu-tests", gpu_count=2), tests=tests)
    with pytest.raises(ValueError, match="selectors"):
        submit_beaker_workload.validate_config(config)


def test_tutorials_workload_rejects_a_test_selection() -> None:
    config = replace(_config(), tests=("tests/a.py",))
    with pytest.raises(ValueError, match="gpu-tests workload only"):
        submit_beaker_workload.validate_config(config)


def test_beaker_client_overrides_include_organization() -> None:
    assert submit_beaker_workload._beaker_client_overrides(_config()) == {
        "default_org": "ai1",
        "default_workspace": "ai1/RegRex-CI",
    }


def test_validate_config_rejects_workspace_from_another_organization() -> None:
    config = replace(_config(), organization="ai2")

    with pytest.raises(ValueError, match="workspace organization"):
        submit_beaker_workload.validate_config(config)


def test_validate_config_rejects_unknown_workload() -> None:
    with pytest.raises(ValueError, match="Unknown Beaker workload"):
        submit_beaker_workload.validate_config(_config(workload="benchmarks"))


def test_build_task_command_rejects_non_sha_ref() -> None:
    with pytest.raises(ValueError, match="SHA"):
        submit_beaker_workload.build_task_command(_config("feat/tutorials"))


def test_main_requires_source_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["submit_beaker_workload.py", "tutorials", *COMMON_ARGS])

    with pytest.raises(ValueError, match="source-archive"):
        submit_beaker_workload.main()


def test_gpu_tests_requires_explicit_gpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["submit_beaker_workload.py", "gpu-tests", *COMMON_ARGS])

    with pytest.raises(ValueError, match="--gpu-count is required"):
        submit_beaker_workload.main()


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], ("tests/",)),
        (
            ["--tests", "tests/a.py::test_x", "--tests", "tests/b.py::test_y"],
            ("tests/a.py::test_x", "tests/b.py::test_y"),
        ),
        (["--tests", "tests/a.py", "tests/b.py", "--tests", "tests/c.py"], ("tests/a.py", "tests/b.py", "tests/c.py")),
    ],
)
def test_repeated_tests_flags_accumulate(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str], expected: tuple[str, ...]
) -> None:
    """A repeated ``--tests`` adds to the selection instead of replacing it."""
    submitted = []
    monkeypatch.setattr(
        submit_beaker_workload, "build_experiment_spec", lambda config, _name: submitted.append(config.tests)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["submit_beaker_workload.py", "gpu-tests", *COMMON_ARGS, "--gpu-count", "1", "--dry-run", *arguments],
    )

    submit_beaker_workload.main()

    assert submitted == [expected]


def test_gpu_count_comes_from_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "tutorials:\n  - execution: cpu\n  - execution: gpu\n    gpu_count: 1\n  - execution: gpu\n    gpu_count: 2\n"
    )

    assert submit_beaker_workload.gpu_count_from_manifest(manifest) == 2


def test_result_destination_rejects_parent_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        submit_beaker_workload._result_destination(tmp_path, "../secret")


def test_pass_counts_separate_skipped_from_passed(tmp_path: Path) -> None:
    report = tmp_path / "junit.xml"
    _junit(
        report,
        [
            "",
            "",
            '<skipped type="pytest.skip" message="CUDA is required"/>',
            '<skipped type="pytest.skip" message="CUDA is required"/>',
            '<skipped type="pytest.skip" message="heavy: ~38 GB RAM; pass --run-heavy to run"/>',
            '<failure message="assert 1 == 2">trace</failure>',
            '<error message="fixture error">trace</error>',
        ],
    )

    counts = submit_beaker_workload.read_pass_counts(report, "suite")

    assert (counts.passed, counts.skipped, counts.failed, counts.missing) == (2, 3, 2, False)
    assert counts.skip_reasons == (("CUDA is required", 2), ("heavy: ~38 GB RAM; pass --run-heavy to run", 1))


def test_missing_report_counts_as_incomplete(tmp_path: Path) -> None:
    counts = submit_beaker_workload.read_pass_counts(tmp_path / "absent.xml", "heavy")

    assert counts.missing
    assert (counts.passed, counts.skipped, counts.failed) == (0, 0, 0)


def _run(succeeded: bool = True) -> object:
    return submit_beaker_workload.BeakerRun(
        url="https://beaker.example/w/1", status="succeeded" if succeeded else "failed", succeeded=succeeded
    )


def test_clear_managed_results_removes_only_report_files(tmp_path: Path) -> None:
    for name in ("junit-suite.xml", "junit-heavy.xml", "gpus.txt", "wall-seconds.txt", "commit-sha.txt", "notes.md"):
        (tmp_path / name).write_text("old")

    submit_beaker_workload.clear_managed_results(tmp_path)

    assert sorted(path.name for path in tmp_path.iterdir()) == ["notes.md"]


def test_summary_rejects_results_from_another_commit(tmp_path: Path) -> None:
    _junit(tmp_path / "junit-suite.xml", [""])
    _junit(tmp_path / "junit-heavy.xml", [""])
    (tmp_path / "commit-sha.txt").write_text("a" * 40 + "\n")

    markdown, complete = submit_beaker_workload.summarize_gpu_tests(tmp_path, _run(), "b" * 40)

    assert not complete
    assert f"report commit `{'a' * 40}`" in markdown


def test_summary_reports_counts_gpus_and_wall_time(tmp_path: Path) -> None:
    _junit(tmp_path / "junit-suite.xml", ["", '<skipped type="pytest.skip" message="needs TensorFlow"/>'])
    _junit(tmp_path / "junit-heavy.xml", ["", ""])
    (tmp_path / "commit-sha.txt").write_text("b" * 40 + "\n")
    (tmp_path / "gpus.txt").write_text("NVIDIA L40S, 46068 MiB\nNVIDIA L40S, 46068 MiB\n")
    (tmp_path / "wall-seconds.txt").write_text("1500\n")

    markdown, complete = submit_beaker_workload.summarize_gpu_tests(tmp_path, _run(), "b" * 40)

    assert complete
    assert "| Passed | Skipped | Failed |" in markdown
    assert "| 1 | 1 | 0 |" in markdown
    assert "| 2 | 0 | 0 |" in markdown
    assert "NVIDIA L40S, 46068 MiB, NVIDIA L40S, 46068 MiB" in markdown
    assert "25 min" in markdown
    assert "- `suite`: needs TensorFlow (1)" in markdown
    assert "https://beaker.example/w/1" in markdown


@pytest.mark.parametrize("problem", ["failed_test", "missing_report", "workload_failed"])
def test_summary_is_incomplete_on_failure_missing_report_or_failed_workload(tmp_path: Path, problem: str) -> None:
    _junit(
        tmp_path / "junit-suite.xml", ['<failure message="boom">trace</failure>' if problem == "failed_test" else ""]
    )
    (tmp_path / "commit-sha.txt").write_text("b" * 40 + "\n")
    if problem != "missing_report":
        _junit(tmp_path / "junit-heavy.xml", [""])

    markdown, complete = submit_beaker_workload.summarize_gpu_tests(
        tmp_path, _run(succeeded=problem != "workload_failed"), "b" * 40
    )

    assert not complete
    if problem == "missing_report":
        assert "| no report | no report | no report |" in markdown


def test_publish_summary_appends_to_github_step_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    summary = tmp_path / "summary.md"
    summary.write_text("earlier\n")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    submit_beaker_workload.publish_summary("## GPU tests\n")

    assert summary.read_text() == "earlier\n## GPU tests\n"
