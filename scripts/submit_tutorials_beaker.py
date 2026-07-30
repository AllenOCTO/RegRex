"""Submit GPU tutorial execution to Beaker and download its results."""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

COMMIT_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
REPOSITORY_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
ORGANIZATION_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class BeakerTutorialConfig:
    """Configuration for one GPU tutorial workload."""

    repository: str
    commit_sha: str
    organization: str
    workspace: str
    budget: str
    image: str
    clusters: tuple[str, ...]
    gpu_count: int


def gpu_count_from_manifest(manifest_path: Path) -> int:
    """Return the largest GPU request in the tutorial manifest."""
    manifest = yaml.safe_load(manifest_path.read_text())
    gpu_counts = [entry["gpu_count"] for entry in manifest.get("tutorials", []) if entry.get("execution") == "gpu"]
    if not gpu_counts or not all(isinstance(count, int) and count > 0 for count in gpu_counts):
        logger.error("Manifest %s has no valid GPU tutorial requests", manifest_path)
        raise ValueError("Tutorial manifest must contain at least one valid GPU request")
    return max(gpu_counts)


def validate_config(config: BeakerTutorialConfig) -> None:
    """Validate values interpolated into the Beaker workload."""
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


def build_task_command(config: BeakerTutorialConfig) -> str:
    """Build the credential-free command executed by Beaker."""
    validate_config(config)
    return f"""\
set -euo pipefail
mkdir -p /work/RegRex /output/notebooks
test -f /source/regrex-source.tar
tar --extract --file /source/regrex-source.tar --directory /work/RegRex
cd /work/RegRex
echo {config.commit_sha} > /output/commit-sha.txt
uv sync --group docs --group notebooks
export MPLBACKEND=module://matplotlib_inline.backend_inline
export REGREX_TUTORIAL_OUTPUT_DIR=/output/tutorial-files
uv run python scripts/tutorial_docs.py execute --execution cpu --output-dir /output/notebooks --artifacts-dir /output/tutorial-files
uv run python scripts/tutorial_docs.py execute --execution gpu --output-dir /output/notebooks --artifacts-dir /output/tutorial-files
uv run python scripts/tutorial_docs.py prepare --executed-dir /output/notebooks
ENABLE_GIT_COMMITTERS=false ENABLE_GIT_REVISION_DATE=false uv run mkdocs build --strict --site-dir /output/site
"""


def _result_destination(output_dir: Path, result_path: str) -> Path:
    path = PurePosixPath(result_path)
    if path.is_absolute() or ".." in path.parts:
        logger.error("Beaker result contains unsafe path: %s", result_path)
        raise ValueError(f"Unsafe Beaker result path: {result_path}")
    return output_dir.joinpath(*path.parts)


def build_experiment_spec(config: BeakerTutorialConfig, source_dataset: str) -> object:
    """Build a Beaker experiment specification without submitting it."""
    from beaker import BeakerDataMount, BeakerExperimentSpec, BeakerJobPriority, BeakerTaskSpec

    task = BeakerTaskSpec.new(
        name=f"tutorials-{config.commit_sha[:12]}",
        beaker_image=config.image,
        cluster=list(config.clusters),
        priority=BeakerJobPriority.low,
        command=["bash", "-c"],
        arguments=[build_task_command(config)],
        datasets=[BeakerDataMount.new(mount_path="/source", beaker=source_dataset)],
        resources={"gpuCount": config.gpu_count},
        result_path="/output",
        preemptible=False,
    )
    return BeakerExperimentSpec(
        description=f"RegRex GPU tutorials at {config.commit_sha}",
        tasks=[task],
        budget=config.budget,
    )


def _beaker_client_overrides(config: BeakerTutorialConfig) -> dict[str, str]:
    """Return explicit defaults for Beaker resource resolution."""
    return {
        "default_org": config.organization,
        "default_workspace": config.workspace,
    }


def run_beaker_job(
    config: BeakerTutorialConfig,
    source_archive: Path,
    output_dir: Path,
    poll_seconds: int,
) -> str:
    """Submit a Beaker workload, wait for completion, and download results."""
    from beaker import Beaker, BeakerWorkloadStatus

    terminal_statuses = {
        BeakerWorkloadStatus.succeeded,
        BeakerWorkloadStatus.failed,
        BeakerWorkloadStatus.canceled,
    }
    with Beaker.from_env(**_beaker_client_overrides(config)) as beaker:
        dataset_name = f"regrex-tutorial-source-{config.commit_sha[:12]}-{int(time.time())}"
        source_dataset = beaker.dataset.create(
            dataset_name,
            source_archive,
            description=f"Temporary RegRex tutorial source at {config.commit_sha}",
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
            if status is not BeakerWorkloadStatus.succeeded:
                logger.error("Beaker workload %s finished with status %s", workload_id, status.name)
                raise RuntimeError(f"Beaker workload failed with status {status.name}: {workload_url}")

            results = beaker.workload.get_results(workload)
            if results is None:
                logger.error("Beaker workload %s succeeded without a result dataset", workload_id)
                raise RuntimeError("Beaker workload did not produce results")

            output_dir.mkdir(parents=True, exist_ok=True)
            for result_file in beaker.dataset.list_files(results):
                destination = _result_destination(output_dir, result_file.path)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("wb") as output:
                    for chunk in beaker.dataset.stream_file(results, result_file.path):
                        output.write(chunk)
            logger.info("Downloaded Beaker results to %s", output_dir)
            return workload_url
        finally:
            beaker.dataset.delete(source_dataset)
            logger.info("Deleted temporary source dataset %s", source_dataset.id)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default="AllenOCTO/RegRex")
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--organization", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--budget", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--cluster", action="append", dest="clusters", required=True)
    parser.add_argument("--manifest", type=Path, default=Path("tutorials/manifest.yaml"))
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("build/beaker-tutorials"))
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    """Submit or inspect a GPU tutorial workload."""
    args = _build_parser().parse_args()
    if args.poll_seconds < 1:
        logger.error("poll-seconds must be positive")
        raise ValueError("poll-seconds must be positive")
    config = BeakerTutorialConfig(
        repository=args.repository,
        commit_sha=args.commit_sha,
        organization=args.organization,
        workspace=args.workspace,
        budget=args.budget,
        image=args.image,
        clusters=tuple(args.clusters),
        gpu_count=gpu_count_from_manifest(args.manifest),
    )
    if args.dry_run:
        logger.info(
            "Validated Beaker GPU tutorial specification: %s",
            build_experiment_spec(config, "regrex-tutorial-source-dry-run"),
        )
        return
    if args.source_archive is None or not args.source_archive.is_file():
        logger.error("source-archive must be an existing git archive")
        raise ValueError("source-archive must be an existing git archive")
    run_beaker_job(config, args.source_archive, args.output_dir, args.poll_seconds)


if __name__ == "__main__":
    main()
