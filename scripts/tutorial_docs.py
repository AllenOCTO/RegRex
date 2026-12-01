"""Build and execute tutorial notebooks from percent-format Python sources."""

from __future__ import annotations

import argparse
import base64
import os
from pathlib import Path
from typing import Literal

import nbformat
from nbclient import NotebookClient

from regrex.tutorials import (
    GENERATED_METADATA_KEY,
    TutorialSpec,
    _source_hash,
    _source_notebook,
    load_manifest,
)
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

FIGURE_MIME_TYPES = {
    ".gif": "image/gif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
}


def _validate_executed_notebook(spec: TutorialSpec, notebook_path: Path) -> nbformat.NotebookNode:
    notebook = nbformat.read(notebook_path, as_version=4)
    metadata = notebook.metadata.get(GENERATED_METADATA_KEY, {})
    expected_hash = _source_hash(spec.source)
    if metadata.get("source_sha256") != expected_hash or metadata.get("environment", {}) != spec.environment:
        logger.error("Executed notebook %s does not match %s", notebook_path, spec.source)
        raise ValueError(f"Executed notebook is stale: {notebook_path}")
    return notebook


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
    source_only: list[TutorialSpec] = []
    for spec in specs:
        executed_path = executed_dir / f"{spec.name}.ipynb" if executed_dir else None
        if executed_path and executed_path.is_file():
            notebook = _validate_executed_notebook(spec, executed_path)
        else:
            notebook = _source_notebook(spec)
            source_only.append(spec)

        output_path = output_dir / f"{spec.name}.ipynb"
        nbformat.write(notebook, output_path)
        outputs.append(output_path)
        logger.info("Prepared tutorial %s", spec.name)
    _report_source_only(source_only)
    return outputs


def _report_source_only(specs: list[TutorialSpec]) -> None:
    """Warn about pages built without outputs and list them in the GitHub step summary."""
    if not specs:
        return
    rows = []
    for spec in specs:
        reason = spec.reason or f"Needs {spec.execution.upper()} execution"
        logger.warning("Tutorial %s has no executed outputs: %s", spec.name, reason)
        rows.append(f"| `{spec.name}` | {spec.execution} | {reason} |")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as summary:
            summary.write(
                f"### {len(specs)} tutorial pages built without outputs\n\n"
                "| Tutorial | Execution | Reason |\n| --- | --- | --- |\n" + "\n".join(rows) + "\n"
            )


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
