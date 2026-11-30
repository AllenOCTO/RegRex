"""Exercise the preview publisher against the source-build artifact layout."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).parents[2] / ".github/workflows/tutorials-preview.yaml"


def _locate_site(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    script = next(
        step["run"] for step in workflow["jobs"]["publish"]["steps"] if step["name"] == "Locate rendered site"
    )
    return subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script],
        cwd=tmp_path,
        env=os.environ | {"GITHUB_ENV": str(tmp_path / "github-env")},
        capture_output=True,
        text=True,
        check=False,
    )


def test_locate_source_site_with_nested_pages(tmp_path: Path) -> None:
    site = tmp_path / "downloaded/tutorial-source-docs-abc123"
    tutorial = site / "tutorials"
    tutorial.mkdir(parents=True)
    (site / "index.html").write_text("Home")
    (tutorial / "index.html").write_text("Tutorials")
    other = tmp_path / "downloaded/coverage-report"
    other.mkdir()
    (other / "index.html").write_text("Coverage")

    result = _locate_site(tmp_path)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "github-env").read_text().strip() == "SITE_DIR=downloaded/tutorial-source-docs-abc123"


@pytest.mark.parametrize("artifact_count", [0, 2])
def test_locate_source_site_requires_one_artifact(tmp_path: Path, artifact_count: int) -> None:
    download = tmp_path / "downloaded"
    download.mkdir()
    for index in range(artifact_count):
        site = download / f"tutorial-source-docs-{index}"
        site.mkdir()
        (site / "index.html").write_text("Home")

    result = _locate_site(tmp_path)

    assert result.returncode != 0
    assert "exactly one" in result.stderr
    assert not (tmp_path / "github-env").exists()
