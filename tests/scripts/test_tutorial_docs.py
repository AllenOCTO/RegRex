"""Tests for scripts/tutorial_docs.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import nbformat
import pytest

SCRIPT_PATH = Path(__file__).parents[2] / "scripts" / "tutorial_docs.py"
SPEC = importlib.util.spec_from_file_location("tutorial_docs", SCRIPT_PATH)
assert SPEC and SPEC.loader
tutorial_docs = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = tutorial_docs
SPEC.loader.exec_module(tutorial_docs)


def _write_tutorial(tmp_path: Path, code: str = "value = 1 + 1\nvalue") -> Path:
    tutorial_dir = tmp_path / "tutorials"
    tutorial_dir.mkdir()
    source = tutorial_dir / "example.py"
    source.write_text(
        "# ---\n# jupyter:\n#   jupytext:\n#     formats: py:percent\n#   kernelspec:\n"
        "#     display_name: Python 3\n#     language: python\n#     name: python3\n# ---\n\n"
        "# %% [markdown]\n# # Example\n\n"
        f"# %%\n{code}\n"
    )
    manifest = tutorial_dir / "manifest.yaml"
    manifest.write_text(
        "version: 1\n"
        "defaults:\n"
        "  kernel: python3\n"
        "  timeout_minutes: 1\n"
        "tutorials:\n"
        "  - name: example\n"
        "    title: Example\n"
        "    execution: cpu\n"
    )
    return manifest


def test_load_manifest_rejects_local_path_in_executable_tutorial(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path, 'GENOME = "/data/user/hg38.fa"')

    with pytest.raises(ValueError, match="absolute local paths"):
        tutorial_docs.load_manifest(manifest)


def test_load_manifest_allows_local_path_in_blocked_tutorial(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path, 'GENOME = "/data/user/hg38.fa"')
    manifest.write_text(
        manifest.read_text().replace(
            "    execution: cpu\n",
            "    execution: blocked\n    reason: Requires private data.\n",
        )
    )

    [spec] = tutorial_docs.load_manifest(manifest)

    assert spec.execution == "blocked"


def test_load_manifest_requires_every_tutorial_to_be_listed(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path)
    (manifest.parent / "unlisted.py").write_text("# %%\n")

    with pytest.raises(ValueError, match="unlisted"):
        tutorial_docs.load_manifest(manifest)


def test_prepare_tutorials_adds_source_status_and_hash(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path)

    [output] = tutorial_docs.prepare_tutorials(manifest, tmp_path / "generated")

    notebook = nbformat.read(output, as_version=4)
    assert "has not been executed" in notebook.cells[0].source
    assert notebook.metadata["regrex_tutorial"]["source"] == "example.py"
    assert len(notebook.metadata["regrex_tutorial"]["source_sha256"]) == 64


def test_prepare_tutorials_rejects_stale_executed_notebook(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path)
    executed_dir = tmp_path / "executed"
    [executed] = tutorial_docs.execute_tutorials(manifest, executed_dir, "cpu")
    (manifest.parent / "example.py").write_text("# %%\nchanged = True\n")

    with pytest.raises(ValueError, match="stale"):
        tutorial_docs.prepare_tutorials(manifest, tmp_path / "generated", executed_dir)

    assert executed.is_file()


def test_execute_tutorials_captures_outputs(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path, "print(1 + 1)")

    [output] = tutorial_docs.execute_tutorials(manifest, tmp_path / "executed", "cpu")

    notebook = nbformat.read(output, as_version=4)
    assert notebook.cells[-1].outputs[0].text.strip() == "2"
