"""Submit a RegRex workload to Beaker, wait for it, and download its results.

Workloads:

* ``tutorials`` executes the GPU tutorials and builds the documentation site.
* ``gpu-tests`` runs the test suite on GPUs, ``heavy`` tests included, and summarizes the
  passed, skipped and failed counts; a skipped test counts as not run, never as passed.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

COMMIT_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
REPOSITORY_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
ORGANIZATION_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")

TUTORIALS = "tutorials"
GPU_TESTS = "gpu-tests"
WORKLOADS = (TUTORIALS, GPU_TESTS)
ALL_TESTS = ("tests/",)  # the default pytest selection of the gpu-tests workload: the whole suite
TEST_SELECTOR_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./:\[\]=,-]*$")  # paths and pytest node IDs

# The two pytest passes of the gpu-tests workload and the JUnit report each one writes under
# /output. Heavy tests (full-width models, pretrained downloads) run serially after the rest
# of the suite so that several multi-GB builds never share one node at the same time.
GPU_TEST_PASSES = (
    ("suite", "junit-suite.xml", "every test but `heavy`, in parallel, with CUDA available"),
    ("heavy", "junit-heavy.xml", "tests marked `heavy`, serially, with `--run-heavy`"),
)
GPU_TEST_MAX_WORKERS = 8  # as many pytest workers as the hosted all-cpu runner has CPUs
GPU_INFO_FILE = "gpus.txt"
WALL_SECONDS_FILE = "wall-seconds.txt"
COMMIT_SHA_FILE = "commit-sha.txt"
# Files the summary reads; removed from the output directory before each download so that a
# workload which leaves some of them out is reported as missing them, never with stale values.
MANAGED_RESULT_FILES = (
    COMMIT_SHA_FILE,
    GPU_INFO_FILE,
    WALL_SECONDS_FILE,
    *(report for _, report, _ in GPU_TEST_PASSES),
)


@dataclass(frozen=True)
class BeakerWorkloadConfig:
    """Configuration for one Beaker workload."""

    workload: str
    repository: str
    commit_sha: str
    organization: str
    workspace: str
    budget: str
    image: str
    clusters: tuple[str, ...]
    gpu_count: int
    tests: tuple[str, ...] = ALL_TESTS  # pytest paths or node IDs both gpu-tests passes select from


@dataclass(frozen=True)
class BeakerRun:
    """Outcome of one submitted workload."""

    url: str
    status: str
    succeeded: bool


@dataclass(frozen=True)
class PassCounts:
    """Test outcomes of one pytest pass, read from its JUnit report."""

    name: str
    passed: int
    skipped: int
    failed: int
    skip_reasons: tuple[tuple[str, int], ...]
    missing: bool = False


def gpu_count_from_manifest(manifest_path: Path) -> int:
    """Return the largest GPU request in the tutorial manifest."""
    manifest = yaml.safe_load(manifest_path.read_text())
    gpu_counts = [entry["gpu_count"] for entry in manifest.get("tutorials", []) if entry.get("execution") == "gpu"]
    if not gpu_counts or not all(isinstance(count, int) and count > 0 for count in gpu_counts):
        logger.error("Manifest %s has no valid GPU tutorial requests", manifest_path)
        raise ValueError("Tutorial manifest must contain at least one valid GPU request")
    return max(gpu_counts)


def validate_config(config: BeakerWorkloadConfig) -> None:
    """Validate values interpolated into the Beaker workload."""
    if config.workload not in WORKLOADS:
        logger.error("Unknown Beaker workload %s; expected one of %s", config.workload, WORKLOADS)
        raise ValueError(f"Unknown Beaker workload: {config.workload}")
    if not COMMIT_SHA_PATTERN.fullmatch(config.commit_sha):
        logger.error("Commit SHA must be 40 lowercase hexadecimal characters: %s", config.commit_sha)
        raise ValueError("Invalid commit SHA")
    if not REPOSITORY_PATTERN.fullmatch(config.repository):
        logger.error("Repository must have owner/name form: %s", config.repository)
        raise ValueError("Invalid repository")
    workspace_org, separator, _ = config.workspace.partition("/")
    if not ORGANIZATION_PATTERN.fullmatch(config.organization):
        logger.error("Invalid Beaker organization: %s", config.organization)
        raise ValueError("Invalid Beaker organization")
    if not separator or workspace_org != config.organization:
        logger.error(
            "Beaker workspace %s does not belong to organization %s",
            config.workspace,
            config.organization,
        )
        raise ValueError("Beaker workspace organization does not match")
    if not config.clusters or config.gpu_count < 1:
        logger.error("Beaker workload requires at least one cluster and one GPU")
        raise ValueError("Beaker workload requires at least one cluster and one GPU")
    if config.workload != GPU_TESTS and config.tests != ALL_TESTS:
        logger.error("--tests applies to the %s workload only", GPU_TESTS)
        raise ValueError(f"--tests applies to the {GPU_TESTS} workload only")
    bad = [
        t
        for t in config.tests
        if not TEST_SELECTOR_PATTERN.fullmatch(t) or ".." in PurePosixPath(t.split("::")[0]).parts
    ]
    if not config.tests or bad:
        logger.error("Test selectors must be relative paths or pytest node IDs inside the repository: %s", bad)
        raise ValueError(f"Invalid test selectors: {bad}")


def _tutorials_command() -> str:
    return """\
mkdir -p /output/notebooks
uv sync --group docs --extra notebooks
export MPLBACKEND=module://matplotlib_inline.backend_inline
export REGREX_TUTORIAL_OUTPUT_DIR=/output/tutorial-files
uv run python scripts/tutorial_docs.py execute --execution cpu --output-dir /output/notebooks --artifacts-dir /output/tutorial-files
uv run python scripts/tutorial_docs.py execute --execution gpu --output-dir /output/notebooks --artifacts-dir /output/tutorial-files
uv run python scripts/tutorial_docs.py prepare --executed-dir /output/notebooks
ENABLE_GIT_COMMITTERS=false ENABLE_GIT_REVISION_DATE=false uv run mkdocs build --strict --site-dir /output/site
"""


def _gpu_tests_command(gpu_count: int, tests: tuple[str, ...]) -> str:
    # Each pass keeps going after failures so that both JUnit reports exist; the final exit status is
    # the last non-zero pytest status, except that status 5 (nothing collected) from one pass is not
    # a failure: a `--tests` selection of heavy-only or ordinary-only cases leaves the other marker
    # pass empty. A selection that neither pass collects fails. `tf` and `crested` provide TensorFlow for the
    # TFRecord conversion and CRESTED porting tests; `s3` matches the hosted all-cpu suite.
    # The archive carries no .git, yet tests/test_config_discovery.py lists tracked configs with
    # `git ls-files`, so the extracted tree becomes a throwaway repository with everything staged.
    # The preflight runs in the pytest environment and aborts the job unless PyTorch can allocate on
    # every requested GPU and NCCL is present, so CUDA tests cannot skip their way to a green run.
    (_, suite_report, _), (_, heavy_report, _) = GPU_TEST_PASSES
    selection = " ".join(shlex.quote(test) for test in tests)
    on_exit = "code=$?; if (( code == 5 )); then empty=$(( empty + 1 )); else status=$code; fi;"
    return f"""\
git init --quiet . && git add --all
uv sync --group dev --group s3 --group tf --group crested
uv run python scripts/check_gpu_preflight.py --gpu-count {gpu_count} --gpu-info-file /output/{GPU_INFO_FILE}
export OMP_NUM_THREADS=1
workers=$(nproc)
if (( workers > {GPU_TEST_MAX_WORKERS} )); then workers={GPU_TEST_MAX_WORKERS}; fi
status=0
empty=0
start=$(date +%s)
uv run pytest {selection} -m "not heavy" -n "$workers" --dist loadscope --no-cov -rs --junitxml=/output/{suite_report} || {{ {on_exit} }}
uv run pytest {selection} -m heavy --run-heavy --no-cov -rs --junitxml=/output/{heavy_report} || {{ {on_exit} }}
echo $(( $(date +%s) - start )) > /output/{WALL_SECONDS_FILE}
if (( empty == 2 )); then echo "no test matched the selection in either pass: {selection}" >&2; status=5; fi
exit "$status"
"""


def build_task_command(config: BeakerWorkloadConfig) -> str:
    """Build the credential-free command executed by Beaker."""
    validate_config(config)
    prelude = f"""\
set -euo pipefail
mkdir -p /work/RegRex /output
test -f /source/regrex-source.tar
tar --extract --file /source/regrex-source.tar --directory /work/RegRex
cd /work/RegRex
echo {config.commit_sha} > /output/{COMMIT_SHA_FILE}
"""
    body = _tutorials_command() if config.workload == TUTORIALS else _gpu_tests_command(config.gpu_count, config.tests)
    return prelude + body


def clear_managed_results(output_dir: Path) -> None:
    """Remove the files the summary reads, so a download never mixes two workloads' results."""
    for name in MANAGED_RESULT_FILES:
        (output_dir / name).unlink(missing_ok=True)


def _result_destination(output_dir: Path, result_path: str) -> Path:
    path = PurePosixPath(result_path)
    if path.is_absolute() or ".." in path.parts:
        logger.error("Beaker result contains unsafe path: %s", result_path)
        raise ValueError(f"Unsafe Beaker result path: {result_path}")
    return output_dir.joinpath(*path.parts)


def build_experiment_spec(config: BeakerWorkloadConfig, source_dataset: str) -> object:
    """Build a Beaker experiment specification without submitting it."""
    from beaker import BeakerDataMount, BeakerExperimentSpec, BeakerJobPriority, BeakerTaskSpec

    resources: dict[str, object] = {"gpuCount": config.gpu_count}
    if config.workload == GPU_TESTS:
        # Parallel pytest workers and DataLoader workers exchange tensors through /dev/shm.
        resources["sharedMemory"] = "8GiB"
    task = BeakerTaskSpec.new(
        name=f"{config.workload}-{config.commit_sha[:12]}",
        beaker_image=config.image,
        cluster=list(config.clusters),
        priority=BeakerJobPriority.low,
        command=["bash", "-c"],
        arguments=[build_task_command(config)],
        datasets=[BeakerDataMount.new(mount_path="/source", beaker=source_dataset)],
        resources=resources,
        result_path="/output",
        preemptible=False,
    )
    return BeakerExperimentSpec(
        description=f"RegRex {config.workload} at {config.commit_sha}",
        tasks=[task],
        budget=config.budget,
    )


def _beaker_client_overrides(config: BeakerWorkloadConfig) -> dict[str, str]:
    """Return explicit defaults for Beaker resource resolution."""
    return {
        "default_org": config.organization,
        "default_workspace": config.workspace,
    }


def run_beaker_job(
    config: BeakerWorkloadConfig,
    source_archive: Path,
    output_dir: Path,
    poll_seconds: int,
) -> BeakerRun:
    """Submit a Beaker workload, wait for completion, and download whatever results it left.

    Results are downloaded for failed workloads too, so a failing test pass still reports
    its counts; the caller decides what a non-``succeeded`` status means.
    """
    from beaker import Beaker, BeakerWorkloadStatus

    terminal_statuses = {
        BeakerWorkloadStatus.succeeded,
        BeakerWorkloadStatus.failed,
        BeakerWorkloadStatus.canceled,
    }
    with Beaker.from_env(**_beaker_client_overrides(config)) as beaker:
        dataset_name = f"regrex-{config.workload}-source-{config.commit_sha[:12]}-{int(time.time())}"
        source_dataset = beaker.dataset.create(
            dataset_name,
            source_archive,
            description=f"Temporary RegRex {config.workload} source at {config.commit_sha}",
            budget=config.budget,
            strip_paths=True,
        )
        logger.info("Uploaded temporary source dataset %s", source_dataset.id)
        try:
            spec = build_experiment_spec(config, source_dataset.id)
            workload = beaker.experiment.create(spec=spec)
            workload_id = workload.experiment.id
            workload_url = beaker.workload.url(workload)
            logger.info("Submitted Beaker workload %s: %s", workload_id, workload_url)

            while BeakerWorkloadStatus(workload.status) not in terminal_statuses:
                time.sleep(poll_seconds)
                workload = beaker.workload.get(workload_id)
                logger.info(
                    "Beaker workload %s status: %s",
                    workload_id,
                    BeakerWorkloadStatus(workload.status).name,
                )

            status = BeakerWorkloadStatus(workload.status)
            results = beaker.workload.get_results(workload)
            if results is None:
                logger.error(
                    "Beaker workload %s finished with status %s and no result dataset", workload_id, status.name
                )
                raise RuntimeError(f"Beaker workload left no results, status {status.name}: {workload_url}")

            output_dir.mkdir(parents=True, exist_ok=True)
            clear_managed_results(output_dir)
            for result_file in beaker.dataset.list_files(results):
                destination = _result_destination(output_dir, result_file.path)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("wb") as output:
                    for chunk in beaker.dataset.stream_file(results, result_file.path):
                        output.write(chunk)
            logger.info("Downloaded Beaker results to %s", output_dir)
            return BeakerRun(
                url=workload_url,
                status=status.name,
                succeeded=status is BeakerWorkloadStatus.succeeded,
            )
        finally:
            beaker.dataset.delete(source_dataset)
            logger.info("Deleted temporary source dataset %s", source_dataset.id)


def read_pass_counts(report_path: Path, name: str) -> PassCounts:
    """Count outcomes in one pytest JUnit report; a missing report counts as a failed pass."""
    if not report_path.is_file():
        return PassCounts(name=name, passed=0, skipped=0, failed=0, skip_reasons=(), missing=True)
    passed = skipped = failed = 0
    reasons: Counter[str] = Counter()
    for case in ET.parse(report_path).getroot().iter("testcase"):
        skip = case.find("skipped")
        if skip is not None:
            skipped += 1
            reasons[skip.get("message") or skip.get("type") or "no reason given"] += 1
        elif case.find("failure") is not None or case.find("error") is not None:
            failed += 1
        else:
            passed += 1
    return PassCounts(
        name=name,
        passed=passed,
        skipped=skipped,
        failed=failed,
        skip_reasons=tuple(sorted(reasons.items(), key=lambda item: (-item[1], item[0]))),
    )


def summarize_gpu_tests(output_dir: Path, run: BeakerRun, commit_sha: str) -> tuple[str, bool]:
    """Render the gpu-tests outcome as Markdown and say whether every pass passed completely."""
    counts = [read_pass_counts(output_dir / report, name) for name, report, _ in GPU_TEST_PASSES]
    sha_file = output_dir / COMMIT_SHA_FILE
    reported_sha = sha_file.read_text().strip() if sha_file.is_file() else None
    gpu_info = output_dir / GPU_INFO_FILE
    gpus = [line.strip() for line in gpu_info.read_text().splitlines() if line.strip()] if gpu_info.is_file() else []
    wall_file = output_dir / WALL_SECONDS_FILE
    wall = f"{int(wall_file.read_text().strip()) / 60:.0f} min" if wall_file.is_file() else "unknown"
    lines = [
        "## GPU tests on Beaker",
        "",
        f"Commit `{commit_sha}`; [Beaker workload]({run.url}) finished `{run.status}`.",
        f"GPUs: {', '.join(gpus) if gpus else 'unknown'}. Test wall time: {wall}.",
        "",
        "| Pass | Passed | Skipped | Failed |",
        "|---|---|---|---|",
    ]
    for (_, _, description), count in zip(GPU_TEST_PASSES, counts, strict=True):
        if count.missing:
            lines.append(f"| `{count.name}`: {description} | no report | no report | no report |")
        else:
            lines.append(f"| `{count.name}`: {description} | {count.passed} | {count.skipped} | {count.failed} |")
    lines += ["", "A skipped test was not run. Skip reasons:", ""]
    reasons = [(count.name, reason, times) for count in counts for reason, times in count.skip_reasons]
    lines += [f"- `{name}`: {reason} ({times})" for name, reason, times in reasons] or ["- none"]
    if reported_sha != commit_sha:
        lines += ["", f"The results report commit `{reported_sha}`, not the requested one."]
    complete = (
        run.succeeded
        and reported_sha == commit_sha
        and all(not count.missing and count.failed == 0 for count in counts)
    )
    return "\n".join(lines) + "\n", complete


def publish_summary(markdown: str) -> None:
    """Log the summary and append it to the GitHub step summary when running in Actions."""
    logger.info("\n%s", markdown)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as summary:
            summary.write(markdown)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--repository", default="AllenOCTO/RegRex")
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--organization", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--budget", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--cluster", action="append", dest="clusters", required=True)
    parser.add_argument(
        "--gpu-count",
        type=int,
        help=f"GPUs per job; required for {GPU_TESTS}, read from --manifest for {TUTORIALS} when omitted",
    )
    parser.add_argument("--manifest", type=Path, default=Path("tutorials/manifest.yaml"))
    parser.add_argument(
        "--tests",
        nargs="+",
        # "extend" so a repeated flag adds to the selection; a non-None default
        # would be extended too, so the whole-suite default is applied after parsing.
        action="extend",
        default=None,
        metavar="SELECTOR",
        help=(
            f"pytest paths or node IDs both {GPU_TESTS} passes select from; repeat or list several "
            "(default: the whole suite)"
        ),
    )
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("build/beaker-workload"))
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _resolve_gpu_count(args: argparse.Namespace) -> int:
    if args.gpu_count is not None:
        return args.gpu_count
    if args.workload == TUTORIALS:
        return gpu_count_from_manifest(args.manifest)
    logger.error("--gpu-count is required for the %s workload", args.workload)
    raise ValueError(f"--gpu-count is required for the {args.workload} workload")


def main() -> None:
    """Submit or inspect a Beaker workload."""
    args = _build_parser().parse_args()
    if args.poll_seconds < 1:
        logger.error("poll-seconds must be positive")
        raise ValueError("poll-seconds must be positive")
    config = BeakerWorkloadConfig(
        workload=args.workload,
        repository=args.repository,
        commit_sha=args.commit_sha,
        organization=args.organization,
        workspace=args.workspace,
        budget=args.budget,
        image=args.image,
        clusters=tuple(args.clusters),
        gpu_count=_resolve_gpu_count(args),
        tests=ALL_TESTS if args.tests is None else tuple(args.tests),
    )
    if args.dry_run:
        logger.info(
            "Validated Beaker %s specification: %s",
            config.workload,
            build_experiment_spec(config, f"regrex-{config.workload}-source-dry-run"),
        )
        return
    if args.source_archive is None or not args.source_archive.is_file():
        logger.error("source-archive must be an existing git archive")
        raise ValueError("source-archive must be an existing git archive")
    run = run_beaker_job(config, args.source_archive, args.output_dir, args.poll_seconds)
    if config.workload == GPU_TESTS:
        markdown, complete = summarize_gpu_tests(args.output_dir, run, config.commit_sha)
        publish_summary(markdown)
        if not complete:
            logger.error("GPU tests did not pass completely; see the summary above")
            raise RuntimeError(f"GPU tests failed or left no report, workload status {run.status}: {run.url}")
    elif not run.succeeded:
        logger.error("Beaker workload finished with status %s", run.status)
        raise RuntimeError(f"Beaker workload failed with status {run.status}: {run.url}")


if __name__ == "__main__":
    main()
