"""Notebook export from source checkouts and installed wheels."""

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import nbformat
import pytest

from regrex import tutorials

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tutorial_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "sources"
    directory.mkdir()
    (directory / "example.py").write_text(
        "# %% [markdown]\n# # Example\n\n# %%\nraise RuntimeError('Do not execute during export')\n"
    )
    (directory / "manifest.yaml").write_text(
        "version: 1\ntutorials:\n  - name: example\n    title: Example\n    execution: cpu\n"
    )
    monkeypatch.setattr(tutorials, "_tutorial_directory", lambda: directory)
    return directory


def test_export_converts_cells_without_executing(tutorial_source: Path, tmp_path: Path) -> None:
    [output] = tutorials.export_tutorials(tmp_path / "nested" / "notebooks")

    notebook = nbformat.read(output, as_version=4)
    nbformat.validate(notebook)
    assert notebook.cells[1].source == "# Example"
    assert notebook.cells[2].source == "raise RuntimeError('Do not execute during export')"
    assert notebook.cells[2].outputs == []
    assert notebook.cells[2].execution_count is None
    metadata = notebook.metadata["regrex_tutorial"]
    assert metadata["source_sha256"] == tutorials._source_hash(tutorial_source / "example.py")


def test_export_rewrites_documentation_links_only_in_markdown(tutorial_source: Path, tmp_path: Path) -> None:
    (tutorial_source / "manifest.yaml").write_text(
        (tutorial_source / "manifest.yaml").read_text()
        + "  - name: companion\n    title: Companion\n    execution: cpu\n"
    )
    (tutorial_source / "companion.py").write_text("# %%\n1 + 1\n")
    (tutorial_source / "example.py").write_text(
        "# %% [markdown]\n"
        "# [Companion](../companion/#section) [Guide](../../../guides/training/#multi-gpu-training)\n"
        "# [API](../../../api/utils/) [External](https://example.com/) [Anchor](#section)\n"
        "# [Installation](../../../getting-started/installation/) [Unknown](../unknown/)\n"
        "# %%\n"
        'text = "[Companion](../companion/)"\n'
    )

    tutorials.export_tutorials(tmp_path / "notebooks")
    notebook = nbformat.read(tmp_path / "notebooks" / "example.ipynb", as_version=4)

    assert "[Companion](companion.ipynb#section)" in notebook.cells[1].source
    assert "[Guide](https://reimagined-lamp-kznyv6q.pages.github.io/dev/guides/training/#multi-gpu-training)" in (
        notebook.cells[1].source
    )
    assert "[API](https://reimagined-lamp-kznyv6q.pages.github.io/dev/api/utils/)" in notebook.cells[1].source
    assert "[External](https://example.com/)" in notebook.cells[1].source
    assert "[Anchor](#section)" in notebook.cells[1].source
    assert "[Installation](https://reimagined-lamp-kznyv6q.pages.github.io/dev/getting-started/installation/)" in (
        notebook.cells[1].source
    )
    assert "[Unknown](../unknown/)" in notebook.cells[1].source
    assert notebook.cells[2].source == 'text = "[Companion](../companion/)"'
    assert (tmp_path / "notebooks" / "companion.ipynb").is_file()


@pytest.mark.parametrize("execution", ["gpu", "blocked", "manual"])
def test_export_preserves_execution_requirements(tutorial_source: Path, tmp_path: Path, execution: str) -> None:
    (tutorial_source / "manifest.yaml").write_text(
        f"version: 1\ntutorials:\n  - name: example\n    title: Example\n    execution: {execution}\n"
        "    gpu_count: 1\n    reason: Requires private data or external side effects.\n"
    )

    [output] = tutorials.export_tutorials(tmp_path / "notebooks")

    notebook = nbformat.read(output, as_version=4)
    assert notebook.metadata["regrex_tutorial"]["execution"] == execution
    assert "has not been executed" in notebook.cells[0].source
    expected = "GPU" if execution == "gpu" else "Requires private data or external side effects."
    assert expected in notebook.cells[0].source


def test_export_checks_all_conflicts_before_writing(tutorial_source: Path, tmp_path: Path) -> None:
    manifest = tutorial_source / "manifest.yaml"
    manifest.write_text(manifest.read_text() + "  - name: another\n    title: Another\n    execution: cpu\n")
    (tutorial_source / "another.py").write_text("# %%\n1 + 1\n")
    destination = tmp_path / "notebooks"
    destination.mkdir()
    existing = destination / "another.ipynb"
    existing.write_text("User edits")

    with pytest.raises(FileExistsError, match="--overwrite"):
        tutorials.export_tutorials(destination)

    assert existing.read_text() == "User edits"
    assert not (destination / "example.ipynb").exists()


def test_export_overwrites_only_named_tutorials(tutorial_source: Path, tmp_path: Path) -> None:
    destination = tmp_path / "notebooks"
    destination.mkdir()
    (destination / "example.ipynb").write_text("Old export")
    unrelated = destination / "my-analysis.ipynb"
    unrelated.write_text("User analysis")

    [output] = tutorials.export_tutorials(destination, overwrite=True)

    nbformat.validate(nbformat.read(output, as_version=4))
    assert unrelated.read_text() == "User analysis"


@pytest.mark.parametrize("overwrite", [False, True])
def test_export_refuses_symlinks(tutorial_source: Path, tmp_path: Path, overwrite: bool) -> None:
    destination = tmp_path / "notebooks"
    destination.mkdir()
    user_file = tmp_path / "analysis.ipynb"
    user_file.write_text("User analysis")
    (destination / "example.ipynb").symlink_to(user_file)

    with pytest.raises(FileExistsError, match="Symbolic links"):
        tutorials.export_tutorials(destination, overwrite=overwrite)

    assert user_file.read_text() == "User analysis"


def test_cli_default_and_conflict_exit(tutorial_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    tutorials.main([])

    assert (tmp_path / "tutorials" / "notebooks" / "example.ipynb").is_file()
    with pytest.raises(SystemExit) as exc:
        tutorials.main([])
    assert exc.value.code == 1


def test_cli_respects_output_directory(tutorial_source: Path, tmp_path: Path) -> None:
    destination = tmp_path / "my tutorials"

    tutorials.main(["--output-dir", str(destination)])

    assert (destination / "example.ipynb").is_file()


def test_cli_reports_missing_notebook_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "jupytext", None)

    with pytest.raises(SystemExit) as exc:
        tutorials.main(["--output-dir", str(tmp_path / "notebooks")])

    assert exc.value.code == 1
    assert "'notebooks' extra" in caplog.text
    assert not (tmp_path / "notebooks").exists()


def test_alphagenome_export_runs_without_a_checkout(tmp_path: Path) -> None:
    tutorials.export_tutorials(tmp_path)

    notebook = nbformat.read(tmp_path / "alphagenome_mpra_finetuning.ipynb", as_version=4)
    code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    intro = "\n".join(cell.source for cell in notebook.cells[:3] if cell.cell_type == "markdown")
    assert "scripts/" not in code  # checkout-only scripts are not shipped in package installs
    assert "no RegRex checkout is required" in " ".join(intro.split())


@pytest.mark.integration
def test_installed_wheel_exports_bundled_sources(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(dist), "--quiet"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    [wheel] = dist.glob("*.whl")
    with ZipFile(wheel) as archive:
        assert not any(name.endswith(".ipynb") for name in archive.namelist())
    site = tmp_path / "site"
    subprocess.run(
        ["uv", "pip", "install", "--no-deps", "--target", str(site), str(wheel), "--quiet"],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = tmp_path / "exported"
    probe = """
import runpy
import sys
from pathlib import Path

site, dependencies, output = sys.argv[1:]
sys.path[:0] = [site, dependencies]
import regrex
assert Path(regrex.__file__).is_relative_to(site), regrex.__file__
sys.argv = ["regrex-tutorials", "--output-dir", output]
runpy.run_path(str(Path(site) / "bin" / "regrex-tutorials"), run_name="__main__")
assert "torch" not in sys.modules
assert "nbclient" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", probe, str(site), str(Path(nbformat.__file__).parents[1]), str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    expected = {path.stem for path in (ROOT / "tutorials").glob("*.py")}
    assert {path.stem for path in output.glob("*.ipynb")} == expected
    for path in output.glob("*.ipynb"):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        assert all(
            cell.execution_count is None and not cell.outputs for cell in notebook.cells if cell.cell_type == "code"
        )
        for cell in notebook.cells:
            if cell.cell_type != "markdown":
                continue
            for link in re.findall(r"\]\(([^)]+)\)", cell.source):
                assert not link.startswith("../"), (path.name, link)
                parsed = urlsplit(link)
                if link.startswith(tutorials.DOCS_URL):
                    assert parsed.path.startswith("/dev/"), link
                    page = ROOT / "docs" / parsed.path.removeprefix("/dev/")
                    assert page.with_suffix(".md").is_file() or (page / "index.md").is_file(), link
                elif not parsed.netloc and parsed.path.endswith(".ipynb"):
                    assert (output / parsed.path).is_file(), (path.name, link)
    attribution = nbformat.read(output / "gradient_attribution.ipynb", as_version=4)
    attribution_markdown = "\n".join(cell.source for cell in attribution.cells if cell.cell_type == "markdown")
    assert "(attribution_validation_ldlr.ipynb)" in attribution_markdown
    design = nbformat.read(output / "sequence_design.ipynb", as_version=4)
    design_markdown = "\n".join(cell.source for cell in design.cells if cell.cell_type == "markdown")
    assert "(https://reimagined-lamp-kznyv6q.pages.github.io/dev/guides/generation/)" in design_markdown
    alphagenome = nbformat.read(output / "alphagenome_mpra_finetuning.ipynb", as_version=4)
    intro = "\n".join(cell.source for cell in alphagenome.cells[:3] if cell.cell_type == "markdown")
    assert "no RegRex checkout is required" in " ".join(intro.split())
