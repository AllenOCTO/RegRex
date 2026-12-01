"""Export editable tutorial notebooks from the installed percent-format sources."""

from __future__ import annotations

import argparse
import ast
import hashlib
import posixpath
import re
from dataclasses import dataclass
from importlib.resources import as_file, files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import yaml

from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    import nbformat

logger = setup_logger(__name__)

Execution = Literal["cpu", "gpu", "blocked", "manual"]
EXECUTION_MODES: set[str] = {"cpu", "gpu", "blocked", "manual"}
GENERATED_METADATA_KEY = "regrex_tutorial"
DOCS_URL = "https://reimagined-lamp-kznyv6q.pages.github.io/dev/"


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
    group: str
    execution: Execution
    source: Path
    kernel: str
    timeout_minutes: int
    gpu_count: int
    minimum_figures: int
    environment: dict[str, str]
    reason: str | None


def group_folder(group: str) -> str:
    """Return the source folder name for a navigation group, e.g. ``"Dilated CNN"`` -> ``"dilated_cnn"``."""
    return re.sub(r"[^a-z0-9]+", "_", group.lower()).strip("_")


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
    seen_groups: set[str] = set()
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

        group = entry.get("group")
        if not isinstance(group, str) or not group.strip():
            logger.error("Tutorial %s must name its documentation group", name)
            raise ValueError(f"Tutorial {name} must have a non-empty group")
        if group in seen_groups and specs[-1].group != group:
            logger.error("Tutorial group %r is split in %s; list its tutorials together", group, manifest_path)
            raise ValueError(f"Tutorials in group {group!r} must be listed together")
        seen_groups.add(group)

        source = tutorial_dir / group_folder(group) / f"{name}.py"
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
                group=group,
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

    candidates = {*tutorial_dir.glob("*.py")}
    for group in seen_groups:
        candidates.update((tutorial_dir / group_folder(group)).glob("*.py"))
    unlisted = candidates - {spec.source for spec in specs}
    if unlisted:
        names = ", ".join(sorted(path.relative_to(tutorial_dir).as_posix() for path in unlisted))
        logger.error("Tutorial sources are missing from %s or outside their group folder: %s", manifest_path, names)
        raise ValueError(f"Tutorial sources missing from manifest or outside their group folder: {names}")
    return specs


def _source_notebook(spec: TutorialSpec) -> nbformat.NotebookNode:
    import jupytext

    notebook = jupytext.read(spec.source)
    notebook.metadata[GENERATED_METADATA_KEY] = {
        "execution": spec.execution,
        "environment": spec.environment,
        "source": spec.source.name,
        "source_sha256": _source_hash(spec.source),
    }
    return notebook


def _tutorial_directory() -> Traversable:
    packaged = files("regrex").joinpath("_tutorial_sources")
    if packaged.is_dir():
        return packaged
    return Path(__file__).resolve().parents[1] / "tutorials"


def export_layout(specs: list[TutorialSpec]) -> dict[str, str]:
    """Map tutorial names to export paths that follow the manifest's group and tutorial order.

    Example: the second tutorial of the third group exports to ``03_dilated_cnn/02_dilated_cnn_finetuning.ipynb``.
    """
    layout: dict[str, str] = {}
    group_dirs: dict[str, str] = {}
    group_sizes: dict[str, int] = {}
    for spec in specs:
        if spec.group not in group_dirs:
            group_dirs[spec.group] = f"{len(group_dirs) + 1:02d}_{group_folder(spec.group)}"
        group_sizes[spec.group] = group_sizes.get(spec.group, 0) + 1
        layout[spec.name] = f"{group_dirs[spec.group]}/{group_sizes[spec.group]:02d}_{spec.name}.ipynb"
    return layout


def _rewrite_exported_links(notebook: nbformat.NotebookNode, layout: dict[str, str], current: str) -> None:
    """Adapt MkDocs-relative links to exported notebooks and published documentation."""
    current_dir = posixpath.dirname(layout[current])

    def sibling_link(match: re.Match[str]) -> str:
        name = match.group(1)
        return posixpath.relpath(layout[name], current_dir) if name in layout else match.group(0)

    for cell in notebook.cells:
        if cell.cell_type != "markdown":
            continue
        cell.source = re.sub(r"(?<=\]\()\.\./([a-zA-Z0-9_]+)/(?=[#?)]|$)", sibling_link, cell.source)
        cell.source = re.sub(r"(?<=\]\()([a-zA-Z0-9_]+)\.ipynb(?=[#?)])", sibling_link, cell.source)
        cell.source = re.sub(
            r"(?<=\]\()\.\./\.\./\.\./(?=(?:guides|api|getting-started|assets)/)", DOCS_URL, cell.source
        )


def export_tutorials(output_dir: Path, *, overwrite: bool = False) -> list[Path]:
    """Convert bundled tutorials without executing them or deleting unrelated files.

    Notebooks are written to the paths from :func:`export_layout`. Existing destinations are refused
    unless ``overwrite`` is explicitly enabled.
    """
    try:
        import jupytext  # noqa: F401
        import nbformat
    except ModuleNotFoundError as exc:
        if exc.name not in {"jupytext", "nbformat"}:
            logger.error("Could not import notebook support: %s", exc)
            raise
        message = "Notebook export requires the 'notebooks' extra. See the installation guide for uv/GitHub setup."
        logger.error(message)
        raise ModuleNotFoundError(message, name=exc.name) from exc

    try:
        with as_file(_tutorial_directory()) as tutorial_dir:
            specs = load_manifest(tutorial_dir / "manifest.yaml")
            layout = export_layout(specs)
            outputs = [output_dir / layout[spec.name] for spec in specs]
            conflicts = [
                path
                for path in outputs
                if path.is_symlink() or path.parent.is_symlink() or (path.exists() and not overwrite)
            ]
            if conflicts:
                names = ", ".join(str(path) for path in conflicts)
                raise FileExistsError(
                    f"Tutorial destinations already exist: {names}. Choose another --output-dir or use "
                    "--overwrite to replace regular files. Symbolic links, including linked section "
                    "folders, are never written through."
                )
            notebooks = [_source_notebook(spec) for spec in specs]
            for spec, notebook, output in zip(specs, notebooks, outputs, strict=True):
                _rewrite_exported_links(notebook, layout, spec.name)
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("w" if overwrite else "x", encoding="utf-8") as handle:
                    nbformat.write(notebook, handle)
                logger.info("Exported tutorial %s", output)
            return outputs
    except (OSError, ValueError) as exc:
        logger.error("Could not export tutorials to %s: %s", output_dir, exc)
        raise


def main(argv: list[str] | None = None) -> None:
    """Run the installed tutorial exporter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("tutorials/notebooks"), help="Destination directory")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing tutorial notebooks (discards edits)")
    args = parser.parse_args(argv)
    try:
        outputs = export_tutorials(args.output_dir, overwrite=args.overwrite)
    except (OSError, ValueError, ModuleNotFoundError):
        parser.exit(1)
    logger.info("Created %d notebooks in %s; no tutorial code was executed.", len(outputs), args.output_dir.resolve())


if __name__ == "__main__":
    main()
