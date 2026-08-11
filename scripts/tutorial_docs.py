"""Build and execute tutorial notebooks from percent-format Python sources."""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jupytext
import nbformat
import yaml
from nbclient import NotebookClient

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

Execution = Literal["cpu", "gpu", "blocked", "manual"]
EXECUTION_MODES: set[str] = {"cpu", "gpu", "blocked", "manual"}
GENERATED_METADATA_KEY = "regrex_tutorial"
FIGURE_MIME_TYPES = {
    ".gif": "image/gif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
}


def _absolute_local_paths(source: Path) -> list[str]:
    """Return absolute filesystem path literals found in Python code."""
    tree = ast.parse(source.read_text(), filename=str(source))
    return sorted(
        {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("/")
        }
    )


@dataclass(frozen=True)
class TutorialSpec:
    """Execution and presentation configuration for one tutorial."""

    name: str
    title: str
    execution: Execution
    source: Path
    kernel: str
    timeout_minutes: int
    gpu_count: int
    minimum_figures: int
    environment: dict[str, str]
    reason: str | None


def _source_hash(source: Path) -> str:
    return hashlib.sha256(source.read_bytes()).hexdigest()


def load_manifest(manifest_path: Path) -> list[TutorialSpec]:
    """Load and validate the tutorial manifest."""
    raw = yaml.safe_load(manifest_path.read_text())
    if not isinstance(raw, dict) or raw.get("version") != 1:
        logger.error("Tutorial manifest %s must declare version: 1", manifest_path)
        raise ValueError("Tutorial manifest must declare version: 1")

    defaults = raw.get("defaults", {})
    entries = raw.get("tutorials")
    if not isinstance(defaults, dict) or not isinstance(entries, list):
        logger.error("Tutorial manifest %s has invalid defaults or tutorials", manifest_path)
        raise ValueError("Tutorial manifest defaults must be a mapping and tutorials must be a list")

    tutorial_dir = manifest_path.parent
    specs: list[TutorialSpec] = []
    seen_names: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            logger.error("Tutorial manifest entries must be mappings: %r", entry)
            raise ValueError("Tutorial manifest entries must be mappings")

        name = entry.get("name")
        execution = entry.get("execution")
        if not isinstance(name, str) or not name:
            logger.error("Tutorial manifest entry has an invalid name: %r", name)
            raise ValueError("Every tutorial must have a non-empty name")
        if name in seen_names:
            logger.error("Tutorial manifest contains duplicate name %s", name)
            raise ValueError(f"Duplicate tutorial name: {name}")
        if execution not in EXECUTION_MODES:
            logger.error("Tutorial %s has unsupported execution mode %r", name, execution)
            raise ValueError(f"Unsupported execution mode for {name}: {execution}")

        source = tutorial_dir / f"{name}.py"
        if not source.is_file():
            logger.error("Tutorial source does not exist: %s", source)
            raise FileNotFoundError(f"Tutorial source does not exist: {source}")
        if execution in {"cpu", "gpu"}:
            local_paths = _absolute_local_paths(source)
            if local_paths:
                paths = ", ".join(local_paths)
                logger.error("Executable tutorial %s contains absolute local paths: %s", name, paths)
                raise ValueError(f"Executable tutorial {name} contains absolute local paths: {paths}")

        reason = entry.get("reason")
        if execution in {"blocked", "manual"} and not isinstance(reason, str):
            logger.error("Tutorial %s must explain why execution is %s", name, execution)
            raise ValueError(f"Tutorial {name} must provide a reason")

        gpu_count = entry.get("gpu_count", 0)
        if execution == "gpu" and (not isinstance(gpu_count, int) or gpu_count < 1):
            logger.error("GPU tutorial %s must request at least one GPU", name)
            raise ValueError(f"GPU tutorial {name} must request at least one GPU")

        timeout_minutes = entry.get("timeout_minutes", defaults.get("timeout_minutes", 30))
        if not isinstance(timeout_minutes, int) or timeout_minutes < 1:
            logger.error("Tutorial %s has invalid timeout_minutes %r", name, timeout_minutes)
            raise ValueError(f"Tutorial {name} must have a positive timeout_minutes")

        minimum_figures = entry.get("minimum_figures", 0)
        if not isinstance(minimum_figures, int) or minimum_figures < 0:
            logger.error("Tutorial %s has invalid minimum_figures %r", name, minimum_figures)
            raise ValueError(f"Tutorial {name} must have a non-negative minimum_figures")

        environment = entry.get("environment", {})
        if not isinstance(environment, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in environment.items()
        ):
            logger.error("Tutorial %s has invalid environment %r", name, environment)
            raise ValueError(f"Tutorial {name} environment must map strings to strings")

        title = entry.get("title")
        kernel = entry.get("kernel", defaults.get("kernel", "python3"))
        if not isinstance(title, str) or not isinstance(kernel, str):
            logger.error("Tutorial %s must have string title and kernel values", name)
            raise ValueError(f"Tutorial {name} must have string title and kernel values")

        specs.append(
            TutorialSpec(
                name=name,
                title=title,
                execution=execution,
                source=source,
                kernel=kernel,
                timeout_minutes=timeout_minutes,
                gpu_count=gpu_count,
                minimum_figures=minimum_figures,
                environment=dict(environment),
                reason=reason,
            )
        )
        seen_names.add(name)

    source_names = {path.stem for path in tutorial_dir.glob("*.py")}
    unlisted = source_names - seen_names
    if unlisted:
        names = ", ".join(sorted(unlisted))
        logger.error("Tutorial sources are missing from %s: %s", manifest_path, names)
        raise ValueError(f"Tutorial sources missing from manifest: {names}")
    return specs


def _source_notebook(spec: TutorialSpec) -> nbformat.NotebookNode:
    notebook = jupytext.read(spec.source)
    notebook.metadata[GENERATED_METADATA_KEY] = {
        "execution": spec.execution,
        "environment": spec.environment,
        "source": spec.source.name,
        "source_sha256": _source_hash(spec.source),
    }
    return notebook


def _validate_executed_notebook(spec: TutorialSpec, notebook_path: Path) -> nbformat.NotebookNode:
    notebook = nbformat.read(notebook_path, as_version=4)
    metadata = notebook.metadata.get(GENERATED_METADATA_KEY, {})
    expected_hash = _source_hash(spec.source)
    if metadata.get("source_sha256") != expected_hash or metadata.get("environment", {}) != spec.environment:
        logger.error("Executed notebook %s does not match %s", notebook_path, spec.source)
        raise ValueError(f"Executed notebook is stale: {notebook_path}")
    return notebook


def _status_cell(spec: TutorialSpec) -> nbformat.NotebookNode:
    if spec.execution in {"blocked", "manual"}:
        detail = spec.reason
    else:
        detail = f"Run the `{spec.execution}` tutorial workflow to generate validated outputs."
    text = f"> **Tutorial execution status:** This source-only rendering has not been executed. {detail}"
    return nbformat.v4.new_markdown_cell(text)


def _append_saved_figures(notebook: nbformat.NotebookNode, figure_dir: Path) -> None:
    """Embed saved tutorial figures in the executed notebook."""
    figure_paths = sorted(
        path for path in figure_dir.rglob("*") if path.is_file() and path.suffix.lower() in FIGURE_MIME_TYPES
    )
    if not figure_paths:
        return

    notebook.cells.append(nbformat.v4.new_markdown_cell("## Generated figures"))
    for index, figure_path in enumerate(figure_paths, start=1):
        mime_type = FIGURE_MIME_TYPES[figure_path.suffix.lower()]
        if mime_type == "image/svg+xml":
            figure_data = figure_path.read_text()
        else:
            figure_data = base64.b64encode(figure_path.read_bytes()).decode("ascii")
        attachment_name = f"figure-{index}{figure_path.suffix.lower()}"
        relative_path = figure_path.relative_to(figure_dir)
        cell = nbformat.v4.new_markdown_cell(f"![Generated figure: {relative_path}](attachment:{attachment_name})")
        cell.attachments = {attachment_name: {mime_type: figure_data}}
        notebook.cells.append(cell)


def _figure_count(notebook: nbformat.NotebookNode) -> int:
    """Count notebook outputs and attachments containing a figure."""
    output_figures = sum(
        any(mime_type.startswith("image/") for mime_type in output.get("data", {}))
        for cell in notebook.cells
        for output in cell.get("outputs", [])
    )
    attachment_figures = sum(
        any(mime_type.startswith("image/") for mime_type in bundle)
        for cell in notebook.cells
        for bundle in cell.get("attachments", {}).values()
    )
    return output_figures + attachment_figures


def prepare_tutorials(manifest_path: Path, output_dir: Path, executed_dir: Path | None = None) -> list[Path]:
    """Create the generated notebooks consumed by MkDocs."""
    specs = load_manifest(manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_paths = {output_dir / f"{spec.name}.ipynb" for spec in specs}
    for stale_path in output_dir.glob("*.ipynb"):
        if stale_path not in expected_paths:
            stale_path.unlink()

    outputs: list[Path] = []
    for spec in specs:
        executed_path = executed_dir / f"{spec.name}.ipynb" if executed_dir else None
        if executed_path and executed_path.is_file():
            notebook = _validate_executed_notebook(spec, executed_path)
        else:
            notebook = _source_notebook(spec)
            notebook.cells.insert(0, _status_cell(spec))

        output_path = output_dir / f"{spec.name}.ipynb"
        nbformat.write(notebook, output_path)
        outputs.append(output_path)
        logger.info("Prepared tutorial %s", spec.name)
    return outputs


def execute_tutorials(
    manifest_path: Path,
    output_dir: Path,
    execution: Literal["cpu", "gpu"],
    names: set[str] | None = None,
    artifacts_dir: Path | None = None,
) -> list[Path]:
    """Execute tutorials configured for one runner class."""
    specs = load_manifest(manifest_path)
    selected = [spec for spec in specs if spec.execution == execution and (names is None or spec.name in names)]
    if names is not None:
        missing = names - {spec.name for spec in selected}
        if missing:
            invalid_names = ", ".join(sorted(missing))
            logger.error("Tutorials are unknown or not configured for %s execution: %s", execution, invalid_names)
            raise ValueError(f"Invalid {execution} tutorial selection: {invalid_names}")

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for spec in selected:
        notebook = _source_notebook(spec)
        client = NotebookClient(
            notebook,
            timeout=spec.timeout_minutes * 60,
            kernel_name=spec.kernel,
            resources={"metadata": {"path": str(spec.source.parent.resolve())}},
        )
        output_path = output_dir / f"{spec.name}.ipynb"
        logger.info("Executing tutorial %s", spec.name)
        try:
            client.execute(env={**os.environ, **spec.environment})
            if artifacts_dir is not None:
                _append_saved_figures(notebook, artifacts_dir / spec.name)
            figure_count = _figure_count(notebook)
            if figure_count < spec.minimum_figures:
                logger.error(
                    "Tutorial %s produced %d figures; expected at least %d",
                    spec.name,
                    figure_count,
                    spec.minimum_figures,
                )
                raise RuntimeError(f"Tutorial {spec.name} did not produce its expected figures")
        finally:
            nbformat.write(notebook, output_path)
        outputs.append(output_path)
    return outputs


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("tutorials/manifest.yaml"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="Prepare notebooks for MkDocs")
    prepare_parser.add_argument("--output-dir", type=Path, default=Path("docs/generated/tutorials"))
    prepare_parser.add_argument("--executed-dir", type=Path)

    execute_parser = subparsers.add_parser("execute", help="Execute one tutorial runner class")
    execute_parser.add_argument("--execution", choices=("cpu", "gpu"), required=True)
    execute_parser.add_argument("--output-dir", type=Path, required=True)
    execute_parser.add_argument("--artifacts-dir", type=Path)
    execute_parser.add_argument("--name", action="append", dest="names")

    subparsers.add_parser("validate", help="Validate the manifest and tutorial conversion")
    return parser


def main() -> None:
    """Run tutorial documentation tooling."""
    args = _build_parser().parse_args()
    if args.command == "prepare":
        prepare_tutorials(args.manifest, args.output_dir, args.executed_dir)
    elif args.command == "execute":
        execute_tutorials(
            args.manifest,
            args.output_dir,
            args.execution,
            set(args.names) if args.names else None,
            args.artifacts_dir,
        )
    else:
        specs = load_manifest(args.manifest)
        for spec in specs:
            _source_notebook(spec)
        logger.info("Validated %d tutorial sources", len(specs))


if __name__ == "__main__":
    main()
