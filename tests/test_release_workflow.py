"""Exercise the release back-merge workflow against a local Git remote."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release-please.yaml"
TAG = "regrex-bio-v9.9.9"
PR_URL = "https://github.com/example/repo/pull/42"

GH_STUB = """\
#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "$GH_LOG"
case "$1 $2" in
  "pr list")
    printf '%s\\n' "${EXISTING_PR:-}"
    ;;
  "pr create")
    printf '%s\\n' "$PR_URL"
    ;;
  *)
    echo "Unexpected gh command: $*" >&2
    exit 1
    ;;
esac
"""

# Rejects the first REJECT_DEV_PUSHES pushes to dev, as if dev moved concurrently.
PRE_RECEIVE_HOOK = """\
#!/usr/bin/env bash
while read -r old new ref; do
  if [ "$ref" = refs/heads/dev ]; then
    count=0
    if [ -f "$DEV_PUSHES" ]; then count=$(cat "$DEV_PUSHES"); fi
    count=$((count + 1))
    printf '%s\\n' "$count" > "$DEV_PUSHES"
    if [ "$count" -le "${REJECT_DEV_PUSHES:-0}" ]; then
      echo "dev moved" >&2
      exit 1
    fi
  fi
done
"""

GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0"}


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(path), *args], env=GIT_ENV, capture_output=True, text=True, check=True)
    return result.stdout.strip()


@pytest.fixture
def release_repo(tmp_path: Path) -> tuple[Path, str]:
    remote = tmp_path / "remote.git"
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], env=GIT_ENV, check=True)
    subprocess.run(["git", "init", "--quiet", "-b", "main", str(repo)], env=GIT_ENV, check=True)
    _git(repo, "config", "user.name", "Release Test")
    _git(repo, "config", "user.email", "release-test@example.invalid")
    (repo / "version.txt").write_text("before\n")
    _git(repo, "add", "version.txt")
    _git(repo, "commit", "--quiet", "-m", "Initial")
    _git(repo, "branch", "dev")
    (repo / "version.txt").write_text("released\n")
    _git(repo, "commit", "--quiet", "-am", "Release")
    _git(repo, "tag", "-a", TAG, "-m", "Release")
    release_sha = _git(repo, "rev-parse", "HEAD")
    (repo / "later.txt").write_text("after release\n")
    _git(repo, "add", "later.txt")
    _git(repo, "commit", "--quiet", "-m", "Later main change")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "--quiet", "origin", "main", "dev", "--tags")
    hook = remote / "hooks" / "pre-receive"
    hook.write_text(PRE_RECEIVE_HOOK)
    hook.chmod(0o755)
    return repo, release_sha


def _run_back_merge(repo: Path, tmp_path: Path, **variables: str) -> subprocess.CompletedProcess[str]:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    (step,) = [
        step for step in workflow["jobs"]["back-merge"]["steps"] if step.get("name") == "Back-merge release into dev"
    ]
    assert "${{" not in step["run"]
    binaries = tmp_path / "bin"
    binaries.mkdir(exist_ok=True)
    gh = binaries / "gh"
    gh.write_text(GH_STUB)
    gh.chmod(0o755)
    env = {
        **GIT_ENV,
        "PATH": f"{binaries}{os.pathsep}{os.environ['PATH']}",
        "GH_TOKEN": "test-token",
        "GH_LOG": str(tmp_path / "gh.log"),
        "DEV_PUSHES": str(tmp_path / "dev-pushes"),
        "PR_URL": PR_URL,
        "TAG": TAG,
        **variables,
    }
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "gh.log"
    return log.read_text().splitlines() if log.exists() else []


def test_back_merge_job_runs_only_after_a_release():
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["back-merge"]
    assert job["needs"] == "release-please"
    assert job["if"] == "needs.release-please.outputs.release_created == 'true'"


def test_back_merge_pushes_release_tag_to_dev_as_merge_commit(release_repo, tmp_path):
    repo, release_sha = release_repo
    old_dev = _git(repo, "rev-parse", "origin/dev")
    result = _run_back_merge(repo, tmp_path)
    assert result.returncode == 0, result.stderr
    assert release_sha != _git(repo, "rev-parse", "origin/main")
    branch = f"refs/heads/release-back-merge/{TAG}"
    assert _git(repo, "ls-remote", "--heads", "origin", branch).split()[0] == release_sha
    assert any(call.startswith("pr create ") for call in _calls(tmp_path))
    _git(repo, "fetch", "--quiet", "origin", "dev")
    assert _git(repo, "rev-list", "--parents", "-n", "1", "origin/dev").split()[1:] == [old_dev, release_sha]
    assert _git(repo, "log", "-1", "--format=%s", "origin/dev") == f"chore: back-merge {TAG} into dev (#42)"
    assert _git(repo, "show", "origin/dev:version.txt") == "released"
    assert not _git(repo, "ls-tree", "--name-only", "origin/dev", "later.txt")


def test_release_already_in_dev_history_needs_no_pr(release_repo, tmp_path):
    repo, _ = release_repo
    _git(repo, "switch", "--quiet", "dev")
    _git(repo, "merge", "--quiet", "--no-ff", TAG, "-m", "Already synced")
    _git(repo, "push", "--quiet", "origin", "dev")
    result = _run_back_merge(repo, tmp_path)
    assert result.returncode == 0, result.stderr
    assert not _calls(tmp_path)


def test_identical_files_without_release_ancestry_still_need_back_merge(release_repo, tmp_path):
    repo, release_sha = release_repo
    _git(repo, "switch", "--quiet", "dev")
    _git(repo, "commit", "--quiet", "--allow-empty", "-m", "Unrelated dev history")
    _git(repo, "cherry-pick", "--quiet", release_sha)
    _git(repo, "push", "--quiet", "origin", "dev")
    assert not _git(repo, "diff", "--name-only", TAG, "dev")
    result = _run_back_merge(repo, tmp_path)
    assert result.returncode == 0, result.stderr
    _git(repo, "fetch", "--quiet", "origin", "dev")
    assert _git(repo, "merge-base", "--is-ancestor", release_sha, "origin/dev") == ""


def test_existing_back_merge_pr_is_reused(release_repo, tmp_path):
    repo, _ = release_repo
    result = _run_back_merge(repo, tmp_path, EXISTING_PR=PR_URL)
    assert result.returncode == 0, result.stderr
    assert not any(call.startswith("pr create ") for call in _calls(tmp_path))


def test_conflicting_back_merge_fails_without_changing_dev(release_repo, tmp_path):
    repo, _ = release_repo
    _git(repo, "switch", "--quiet", "dev")
    (repo / "version.txt").write_text("dev change\n")
    _git(repo, "commit", "--quiet", "-am", "Conflicting dev change")
    _git(repo, "push", "--quiet", "origin", "dev")
    old_dev = _git(repo, "rev-parse", "dev")
    result = _run_back_merge(repo, tmp_path)
    assert result.returncode != 0
    assert "conflicts" in result.stdout
    assert _git(repo, "ls-remote", "--heads", "origin", "refs/heads/dev").split()[0] == old_dev


def test_rejected_dev_push_is_retried(release_repo, tmp_path):
    repo, release_sha = release_repo
    result = _run_back_merge(repo, tmp_path, REJECT_DEV_PUSHES="1")
    assert result.returncode == 0, result.stderr
    _git(repo, "fetch", "--quiet", "origin", "dev")
    assert _git(repo, "merge-base", "--is-ancestor", release_sha, "origin/dev") == ""


def test_persistently_rejected_dev_push_fails_the_workflow(release_repo, tmp_path):
    repo, _ = release_repo
    old_dev = _git(repo, "rev-parse", "origin/dev")
    result = _run_back_merge(repo, tmp_path, REJECT_DEV_PUSHES="3")
    assert result.returncode != 0
    assert "Could not push the back-merge to dev" in result.stdout
    assert _git(repo, "ls-remote", "--heads", "origin", "refs/heads/dev").split()[0] == old_dev


def test_release_not_in_main_is_rejected(release_repo, tmp_path):
    repo, _ = release_repo
    _git(repo, "switch", "--quiet", "dev")
    _git(repo, "commit", "--quiet", "--allow-empty", "-m", "Unreleased dev commit")
    _git(repo, "tag", "not-a-main-release")
    _git(repo, "push", "--quiet", "origin", "dev", "--tags")
    result = _run_back_merge(repo, tmp_path, TAG="not-a-main-release")
    assert result.returncode != 0
    assert "not in main's history" in result.stdout
    assert not _calls(tmp_path)


def test_changed_release_branch_is_not_overwritten(release_repo, tmp_path):
    repo, _ = release_repo
    branch = f"release-back-merge/{TAG}"
    old_dev = _git(repo, "rev-parse", "origin/dev")
    _git(repo, "switch", "--quiet", "-c", branch, "dev")
    (repo / "manual-resolution.txt").write_text("preserve this work\n")
    _git(repo, "add", "manual-resolution.txt")
    _git(repo, "commit", "--quiet", "-m", "Manual conflict resolution")
    manual_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "push", "--quiet", "origin", branch)
    result = _run_back_merge(repo, tmp_path)
    assert result.returncode != 0
    assert _git(repo, "ls-remote", "--heads", "origin", f"refs/heads/{branch}").split()[0] == manual_sha
    assert _git(repo, "ls-remote", "--heads", "origin", "refs/heads/dev").split()[0] == old_dev
