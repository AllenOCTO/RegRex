"""Exercise scripts/pages_branch.sh against local Git repositories."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "pages_branch.sh"
SHA_A = "a" * 40
SHA_B = "b" * 40


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _run(tmp_path: Path, *args: str) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    output = tmp_path / "github-output"
    output.write_text("")
    result = subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=tmp_path,
        env=os.environ | {"GITHUB_OUTPUT": str(output), "PAGES_RETRY_DELAY": "0"},
        capture_output=True,
        text=True,
        check=False,
    )
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    return result, outputs


def _clone(tmp_path: Path, origin: Path, name: str) -> Path:
    clone = tmp_path / name
    _git(tmp_path, "clone", "--quiet", "--branch", "gh-pages", str(origin), str(clone))
    _git(clone, "config", "user.name", "Test")
    _git(clone, "config", "user.email", "test@example.com")
    return clone


@pytest.fixture
def origin(tmp_path: Path) -> Path:
    """Create a bare remote whose gh-pages branch holds one production version."""
    seed = tmp_path / "seed"
    seed.mkdir()
    _git(seed, "init", "--quiet", "--initial-branch", "gh-pages")
    _git(seed, "config", "user.name", "Test")
    _git(seed, "config", "user.email", "test@example.com")
    (seed / "dev").mkdir()
    (seed / "dev" / "index.html").write_text("dev")
    _git(seed, "add", ".")
    _git(seed, "commit", "--quiet", "-m", "seed")
    remote = tmp_path / "origin.git"
    _git(tmp_path, "clone", "--quiet", "--bare", str(seed), str(remote))
    return remote


def _site(tmp_path: Path, name: str, text: str) -> Path:
    site = tmp_path / name
    site.mkdir()
    (site / "index.html").write_text(text)
    return site


def _remote_file(origin: Path, path: str) -> str:
    return _git(origin, "show", f"gh-pages:{path}")


def test_publish_source_preview_pushes_site_and_marker(tmp_path: Path, origin: Path) -> None:
    pages = _clone(tmp_path, origin, "pages")
    site = _site(tmp_path, "site", "source")

    result, outputs = _run(tmp_path, "publish-preview", "pages", "pr-7", str(site), "source", SHA_A)

    assert result.returncode == 0, result.stderr
    assert outputs["changed"] == "true"
    assert outputs["commit_sha"] == _git(origin, "rev-parse", "gh-pages")
    assert _remote_file(origin, "previews/pr-7/index.html") == "source"
    assert _remote_file(origin, "previews/pr-7/.preview-build") == f"source {SHA_A}"
    assert _remote_file(origin, "dev/index.html") == "dev"
    assert pages.is_dir()


def test_source_preview_keeps_executed_preview_of_same_commit(tmp_path: Path, origin: Path) -> None:
    _clone(tmp_path, origin, "pages")
    executed = _site(tmp_path, "executed", "executed")
    source = _site(tmp_path, "source", "source")
    first, _ = _run(tmp_path, "publish-preview", "pages", "pr-7", str(executed), "executed", SHA_A)
    assert first.returncode == 0, first.stderr

    same, same_outputs = _run(tmp_path, "publish-preview", "pages", "pr-7", str(source), "source", SHA_A)
    assert same.returncode == 0, same.stderr
    assert same_outputs["changed"] == "false"
    assert _remote_file(origin, "previews/pr-7/index.html") == "executed"

    newer, newer_outputs = _run(tmp_path, "publish-preview", "pages", "pr-7", str(source), "source", SHA_B)
    assert newer.returncode == 0, newer.stderr
    assert newer_outputs["changed"] == "true"
    assert _remote_file(origin, "previews/pr-7/.preview-build") == f"source {SHA_B}"


def test_preview_update_starts_from_latest_remote(tmp_path: Path, origin: Path) -> None:
    pages = _clone(tmp_path, origin, "pages")
    other = _clone(tmp_path, origin, "other")
    (other / "dev" / "index.html").write_text("redeployed")
    _git(other, "commit", "--quiet", "-am", "redeploy dev")
    _git(other, "push", "--quiet", "origin", "gh-pages")
    site = _site(tmp_path, "site", "source")

    result, _ = _run(tmp_path, "publish-preview", str(pages), "pr-7", str(site), "source", SHA_A)

    assert result.returncode == 0, result.stderr
    assert _remote_file(origin, "dev/index.html") == "redeployed"
    assert _remote_file(origin, "previews/pr-7/index.html") == "source"


def test_delete_preview_removes_directory_once(tmp_path: Path, origin: Path) -> None:
    _clone(tmp_path, origin, "pages")
    site = _site(tmp_path, "site", "source")
    _run(tmp_path, "publish-preview", "pages", "pr-7", str(site), "source", SHA_A)

    deleted, deleted_outputs = _run(tmp_path, "delete-preview", "pages", "pr-7")
    repeated, repeated_outputs = _run(tmp_path, "delete-preview", "pages", "pr-7")

    assert deleted.returncode == 0, deleted.stderr
    assert deleted_outputs["changed"] == "true"
    assert repeated.returncode == 0, repeated.stderr
    assert repeated_outputs["changed"] == "false"
    assert "previews" not in _git(origin, "ls-tree", "--name-only", "gh-pages")


def test_push_rebases_production_commit_over_concurrent_preview(tmp_path: Path, origin: Path) -> None:
    production = _clone(tmp_path, origin, "production")
    (production / "dev" / "index.html").write_text("new dev")
    _git(production, "commit", "--quiet", "-am", "Deployed to dev")
    _clone(tmp_path, origin, "preview")
    site = _site(tmp_path, "site", "source")
    published, _ = _run(tmp_path, "publish-preview", "preview", "pr-7", str(site), "source", SHA_A)
    assert published.returncode == 0, published.stderr

    result, outputs = _run(tmp_path, "push", "production")

    assert result.returncode == 0, result.stderr
    assert outputs["changed"] == "true"
    assert _remote_file(origin, "dev/index.html") == "new dev"
    assert _remote_file(origin, "previews/pr-7/index.html") == "source"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("publish-preview", "pages", "main", "site", "source", SHA_A), "pr-N form"),
        (("publish-preview", "pages", "pr-7", "site", "draft", SHA_A), "source or executed"),
        (("publish-preview", "pages", "pr-7", "site", "source", "abc"), "full lowercase SHA"),
        (("publish-preview", "pages", "pr-7", "missing", "source", SHA_A), "no index.html"),
        (("delete-preview", "pages", "../dev"), "pr-N form"),
    ],
)
def test_invalid_preview_arguments_are_rejected(
    tmp_path: Path, origin: Path, args: tuple[str, ...], message: str
) -> None:
    _clone(tmp_path, origin, "pages")
    _site(tmp_path, "site", "source")
    before = _git(origin, "rev-parse", "gh-pages")

    result, _ = _run(tmp_path, *args)

    assert result.returncode != 0
    assert message in result.stderr
    assert _git(origin, "rev-parse", "gh-pages") == before
