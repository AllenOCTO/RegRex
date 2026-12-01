"""Packaging contracts that a pip install of the published wheel relies on."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))


def _hydra_entry_modules() -> list[str]:
    """Names of `regrex/*.py` modules whose `main` is a `@hydra.main` command."""
    modules = []
    for path in sorted((REPO / "regrex").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "main":
                decorators = [ast.unparse(decorator) for decorator in node.decorator_list]
                if any(decorator.startswith("hydra.main(") for decorator in decorators):
                    modules.append(path.stem)
    return modules


@pytest.mark.parametrize("module", _hydra_entry_modules())
def test_every_hydra_entry_point_is_a_console_script(module: str) -> None:
    """A pip install gets a `regrex-<entry>` command for each Hydra entry point."""
    scripts = PYPROJECT["project"]["scripts"]
    assert scripts.get(f"regrex-{module.replace('_', '-')}") == f"regrex.{module}:main"


def test_uv_sources_only_select_package_indexes() -> None:
    """uv-only sources must not replace a PyPI dependency with a git, path or URL source.

    The published wheel's metadata carries no `tool.uv.sources`, so pip resolves every
    dependency from PyPI; any other source would make uv test different code than pip installs.
    """
    for name, sources in PYPROJECT["tool"]["uv"].get("sources", {}).items():
        for source in sources if isinstance(sources, list) else [sources]:
            assert set(source) <= {"index", "marker"}, f"{name} uses a non-index uv source: {source}"
