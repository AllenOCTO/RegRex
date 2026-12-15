"""Exercise scripts/pages_branch.sh against local Git repositories."""

from __future__ import annotations

import os
import subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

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


@pytest.mark.parametrize(
    ("kind", "changed", "markers", "expected_kind", "requests_build"),
    [
        ("source", False, [None, f"source {SHA_B}", f"source {SHA_A}"], "source", True),
        ("executed", True, [f"source {SHA_A}", f"executed {SHA_A}"], "executed", True),
        ("source", False, [f"executed {SHA_A}"], "executed", False),
        ("source", True, [f"source {SHA_A}"], "source", True),
    ],
)
def test_share_preview_waits_for_deployed_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    changed: bool,
    markers: list[str | None],
    expected_kind: str,
    requests_build: bool,
) -> None:
    preview = tmp_path / "pages" / "previews" / "pr-7"
    preview.mkdir(parents=True)
    (preview / ".preview-build").write_text(f"{kind} {SHA_A}\n")
    # Verify that a retry still requests a build for a stale site and only
    # posts a comment after the preview serves the requested revision.
    paths: list[str] = []

    class MarkerHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            marker = markers[len(paths)]
            paths.append(self.path)
            self.send_response(404 if marker is None else 200)
            self.end_headers()
            if marker is not None:
                self.wfile.write(marker.encode())

    for command, script in {"sleep": ":", "gh": 'echo "$*" >> gh-calls'}.items():
        executable = tmp_path / command
        executable.write_text(f"#!/bin/sh\n{script}\n")
        executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))

    with HTTPServer(("127.0.0.1", 0), MarkerHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/previews/pr-7/"
        try:
            result, _ = _run(tmp_path, "share-preview", "pages", "7", url, SHA_A, str(changed).lower())
        finally:
            server.shutdown()
            thread.join()

    assert result.returncode == 0, result.stderr
    assert len(paths) == len(markers)
    assert all(path.startswith("/previews/pr-7/.preview-build?") for path in paths)
    calls = (tmp_path / "gh-calls").read_text()
    assert calls.count("--method POST repos/owner/repo/pages/builds") == int(requests_build)
    assert calls.count("--method POST repos/owner/repo/issues/7/comments") == 1
    expected_label = "with executed tutorials" if expected_kind == "executed" else "source only"
    assert expected_label in calls and SHA_A in calls and url in calls
