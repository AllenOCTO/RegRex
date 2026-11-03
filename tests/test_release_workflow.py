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
  "pr view")
    count=0
    if [ -f "$GH_VIEWS" ]; then count=$(cat "$GH_VIEWS"); fi
    count=$((count + 1))
    printf '%s\\n' "$count" > "$GH_VIEWS"
    if [ "$count" -le "${UNKNOWN_VIEWS:-0}" ]; then
      echo UNKNOWN
    else
      echo "${MERGEABILITY:-MERGEABLE}"
    fi
    ;;
  "pr merge")
    if [ "${FAIL_MERGE:-0}" = 1 ]; then
      echo "merge denied" >&2
      exit 1
    fi
    if [ "${SKIP_UPDATE:-0}" != 1 ]; then
      release_sha="${!#}"
      dev_sha="$(git rev-parse origin/dev)"
      tree="$(git merge-tree --write-tree "$dev_sha" "$release_sha")"
      merged="$(printf 'Automated back-merge\\n' | git commit-tree "$tree" -p "$dev_sha" -p "$release_sha")"
      git push --quiet origin "$merged:refs/heads/dev"
    fi
    ;;
  *)
    echo "Unexpected gh command: $*" >&2
    exit 1
    ;;
esac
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
    return repo, release_sha


def _run_back_merge(repo: Path, tmp_path: Path, **variables: str) -> subprocess.CompletedProcess[str]:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    (step,) = [
        step
        for step in workflow["jobs"]["back-merge"]["steps"]
        if step.get("name") == "Open back-merge PR (main -> dev)"
    ]
    assert "${{" not in step["run"]
    binaries = tmp_path / "bin"
    binaries.mkdir(exist_ok=True)
    gh = binaries / "gh"
    gh.write_text(GH_STUB)
    gh.chmod(0o755)
    sleep = binaries / "sleep"
    sleep.write_text("#!/usr/bin/env bash\nexit 0\n")
    sleep.chmod(0o755)
    env = {
        **GIT_ENV,
        "PATH": f"{binaries}{os.pathsep}{os.environ['PATH']}",
        "GH_TOKEN": "test-token",
        "GH_LOG": str(tmp_path / "gh.log"),
        "GH_VIEWS": str(tmp_path / "gh-views"),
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


def test_back_merge_uses_release_tag_and_bypasses_with_merge_commit(release_repo, tmp_path):
    repo, release_sha = release_repo
    result = _run_back_merge(repo, tmp_path)
    assert result.returncode == 0, result.stderr
    assert release_sha != _git(repo, "rev-parse", "origin/main")
    branch = f"refs/heads/release-back-merge/{TAG}"
    assert _git(repo, "ls-remote", "--heads", "origin", branch).split()[0] == release_sha
    calls = _calls(tmp_path)
    assert any(call.startswith("pr create ") for call in calls)
    assert f"pr merge {PR_URL} --admin --merge --match-head-commit {release_sha}" in calls
    assert _git(repo, "merge-base", "--is-ancestor", release_sha, "origin/dev") == ""
    assert len(_git(repo, "rev-list", "--parents", "-n", "1", "origin/dev").split()) == 3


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
    assert any(call.startswith("pr merge ") for call in _calls(tmp_path))


def test_existing_back_merge_pr_is_reused(release_repo, tmp_path):
    repo, release_sha = release_repo
    result = _run_back_merge(repo, tmp_path, EXISTING_PR=PR_URL)
    assert result.returncode == 0, result.stderr
    calls = _calls(tmp_path)
    assert not any(call.startswith("pr create ") for call in calls)
    assert f"pr merge {PR_URL} --admin --merge --match-head-commit {release_sha}" in calls


def test_waits_for_github_to_determine_mergeability(release_repo, tmp_path):
    repo, _ = release_repo
    result = _run_back_merge(repo, tmp_path, UNKNOWN_VIEWS="2")
    assert result.returncode == 0, result.stderr
    assert len([call for call in _calls(tmp_path) if call.startswith("pr view ")]) == 3
    assert any(call.startswith("pr merge ") for call in _calls(tmp_path))


def test_conflicting_back_merge_fails_and_is_not_merged(release_repo, tmp_path):
    repo, _ = release_repo
    result = _run_back_merge(repo, tmp_path, MERGEABILITY="CONFLICTING")
    assert result.returncode != 0
    assert "conflict" in (result.stdout + result.stderr).lower()
    assert not any(call.startswith("pr merge ") for call in _calls(tmp_path))


def test_failed_merge_fails_the_workflow(release_repo, tmp_path):
    repo, _ = release_repo
    result = _run_back_merge(repo, tmp_path, FAIL_MERGE="1")
    assert result.returncode != 0
    assert "::error::" in result.stdout
    assert "merge denied" in result.stderr


def test_missing_dev_update_fails_the_workflow(release_repo, tmp_path):
    repo, _ = release_repo
    result = _run_back_merge(repo, tmp_path, SKIP_UPDATE="1")
    assert result.returncode != 0
    assert "not in dev's history" in result.stdout


def test_unknown_mergeability_times_out_without_merging(release_repo, tmp_path):
    repo, _ = release_repo
    result = _run_back_merge(repo, tmp_path, MERGEABILITY="UNKNOWN")
    assert result.returncode != 0
    assert "could not determine" in result.stdout
    assert not any(call.startswith("pr merge ") for call in _calls(tmp_path))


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
    _git(repo, "switch", "--quiet", "-c", branch, "dev")
    (repo / "manual-resolution.txt").write_text("preserve this work\n")
    _git(repo, "add", "manual-resolution.txt")
    _git(repo, "commit", "--quiet", "-m", "Manual conflict resolution")
    manual_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "push", "--quiet", "origin", branch)
    result = _run_back_merge(repo, tmp_path)
    assert result.returncode != 0
    assert _git(repo, "ls-remote", "--heads", "origin", f"refs/heads/{branch}").split()[0] == manual_sha
    assert not any(call.startswith("pr merge ") for call in _calls(tmp_path))
