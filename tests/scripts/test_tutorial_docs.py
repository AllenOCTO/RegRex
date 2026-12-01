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


def _write_tutorial(
    tmp_path: Path,
    code: str = "value = 1 + 1\nvalue",
    *,
    timeout_minutes: int = 1,
) -> Path:
    tutorial_dir = tmp_path / "tutorials"
    (tutorial_dir / "basics").mkdir(parents=True)
    source = tutorial_dir / "basics" / "example.py"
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
        f"  timeout_minutes: {timeout_minutes}\n"
        "tutorials:\n"
        "  - name: example\n"
        "    title: Example\n"
        "    group: Basics\n"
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


@pytest.mark.parametrize("location", ["unlisted.py", "basics/unlisted.py"])
def test_load_manifest_requires_every_tutorial_to_be_listed(tmp_path: Path, location: str) -> None:
    manifest = _write_tutorial(tmp_path)
    (manifest.parent / location).write_text("# %%\n")

    with pytest.raises(ValueError, match=location):
        tutorial_docs.load_manifest(manifest)


def test_load_manifest_ignores_python_outside_group_folders(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path)
    (manifest.parent / "scratch").mkdir()
    (manifest.parent / "scratch" / "notes.py").write_text("# %%\n")

    [spec] = tutorial_docs.load_manifest(manifest)

    assert spec.source == manifest.parent / "basics" / "example.py"


def test_load_manifest_rejects_non_string_environment_values(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path)
    manifest.write_text(
        manifest.read_text().replace(
            "    execution: cpu\n",
            "    execution: cpu\n    environment:\n      TUTORIAL_LIMIT: 1\n",
        )
    )

    with pytest.raises(ValueError, match="environment must map strings to strings"):
        tutorial_docs.load_manifest(manifest)


def test_prepare_tutorials_reports_source_only_pages_outside_the_notebook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    manifest = _write_tutorial(tmp_path)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    [output] = tutorial_docs.prepare_tutorials(manifest, tmp_path / "generated")

    notebook = nbformat.read(output, as_version=4)
    assert notebook.cells[0].source == "# Example"
    assert "Tutorial example has no executed outputs: Needs CPU execution" in caplog.text
    assert "| `example` | cpu | Needs CPU execution |" in summary.read_text()
    assert notebook.metadata["regrex_tutorial"]["source"] == "example.py"
    assert len(notebook.metadata["regrex_tutorial"]["source_sha256"]) == 64
    assert notebook.metadata["regrex_tutorial"]["environment"] == {}


def test_prepare_tutorials_preserves_mkdocs_relative_links(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path)
    manifest.parent.joinpath("basics", "example.py").write_text(
        "# %% [markdown]\n# [Guide](../../../guides/training/) [Tutorial](../example/)\n"
    )

    [output] = tutorial_docs.prepare_tutorials(manifest, tmp_path / "generated")

    notebook = nbformat.read(output, as_version=4)
    assert "[Guide](../../../guides/training/)" in notebook.cells[0].source
    assert "[Tutorial](../example/)" in notebook.cells[0].source


@pytest.mark.slow
def test_prepare_tutorials_rejects_stale_executed_notebook(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path)
    executed_dir = tmp_path / "executed"
    [executed] = tutorial_docs.execute_tutorials(manifest, executed_dir, "cpu")
    (manifest.parent / "basics" / "example.py").write_text("# %%\nchanged = True\n")

    with pytest.raises(ValueError, match="stale"):
        tutorial_docs.prepare_tutorials(manifest, tmp_path / "generated", executed_dir)

    assert executed.is_file()


@pytest.mark.slow
def test_prepare_tutorials_rejects_notebook_from_different_environment(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path, "import os\nprint(os.environ['TUTORIAL_MODE'])")
    manifest.write_text(
        manifest.read_text().replace(
            "    execution: cpu\n",
            "    execution: cpu\n    environment:\n      TUTORIAL_MODE: preview\n",
        )
    )
    executed_dir = tmp_path / "executed"
    tutorial_docs.execute_tutorials(manifest, executed_dir, "cpu")
    manifest.write_text(manifest.read_text().replace("TUTORIAL_MODE: preview", "TUTORIAL_MODE: full"))

    with pytest.raises(ValueError, match="stale"):
        tutorial_docs.prepare_tutorials(manifest, tmp_path / "generated", executed_dir)


@pytest.mark.slow
def test_execute_tutorials_captures_outputs(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path, "print(1 + 1)")

    [output] = tutorial_docs.execute_tutorials(manifest, tmp_path / "executed", "cpu")

    notebook = nbformat.read(output, as_version=4)
    assert notebook.cells[-1].outputs[0].text.strip() == "2"


@pytest.mark.slow
def test_execute_tutorials_sets_manifest_environment(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path, "import os\nprint(os.environ['TUTORIAL_MODE'])")
    manifest.write_text(
        manifest.read_text().replace(
            "    execution: cpu\n",
            "    execution: cpu\n    environment:\n      TUTORIAL_MODE: preview\n",
        )
    )

    [output] = tutorial_docs.execute_tutorials(manifest, tmp_path / "executed", "cpu")

    notebook = nbformat.read(output, as_version=4)
    assert notebook.cells[-1].outputs[0].text.strip() == "preview"


@pytest.mark.slow
def test_execute_tutorials_embeds_saved_figures(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    figure_dir = artifacts_dir / "example"
    figure_dir.mkdir(parents=True)
    (figure_dir / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (figure_dir / "plot.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>")
    manifest = _write_tutorial(tmp_path, "print('done')")

    [output] = tutorial_docs.execute_tutorials(
        manifest,
        tmp_path / "executed",
        "cpu",
        artifacts_dir=artifacts_dir,
    )

    notebook = nbformat.read(output, as_version=4)
    assert notebook.cells[-3].source == "## Generated figures"
    assert "Generated figure: plot.png" in notebook.cells[-2].source
    assert notebook.cells[-2].attachments["figure-1.png"]["image/png"] == "iVBORw0KGgo="
    assert "Generated figure: plot.svg" in notebook.cells[-1].source
    assert notebook.cells[-1].attachments["figure-2.svg"]["image/svg+xml"].startswith("<svg")


@pytest.mark.slow
def test_execute_tutorials_captures_inline_figures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    manifest = _write_tutorial(
        tmp_path,
        "import matplotlib.pyplot as plt\nfrom regrex.models import load_model\nplt.plot([0, 1], [0, 1])\nplt.show()",
        # Cold model imports can exceed a minute when pytest workers compete for resources.
        timeout_minutes=5,
    )
    manifest.write_text(
        manifest.read_text().replace("    execution: cpu\n", "    execution: cpu\n    minimum_figures: 1\n")
    )

    [output] = tutorial_docs.execute_tutorials(manifest, tmp_path / "executed", "cpu")

    notebook = nbformat.read(output, as_version=4)
    mime_types = {
        mime_type
        for cell in notebook.cells
        for output in cell.get("outputs", [])
        for mime_type in output.get("data", {})
    }
    assert "image/png" in mime_types


@pytest.mark.slow
def test_execute_tutorials_rejects_missing_expected_figures(tmp_path: Path) -> None:
    manifest = _write_tutorial(tmp_path, "print('no figure')")
    manifest.write_text(
        manifest.read_text().replace(
            "    execution: cpu\n",
            "    execution: cpu\n    minimum_figures: 1\n",
        )
    )

    with pytest.raises(RuntimeError, match="expected figures"):
        tutorial_docs.execute_tutorials(manifest, tmp_path / "executed", "cpu")


def test_tutorial_code_controls_preserve_jupyter_cell_layout() -> None:
    docs_dir = Path(__file__).parents[2] / "docs"
    script = (docs_dir / "javascripts" / "tutorial-code.js").read_text()
    stylesheet = (docs_dir / "stylesheets" / "extra.css").read_text()

    assert ".jp-CodeCell > .jp-Cell-inputWrapper" in script
    assert "codeBlock.replaceWith" not in script
    assert ".tutorial-code > .jp-InputArea[hidden]" in stylesheet
    assert "min-width: 0" in stylesheet
