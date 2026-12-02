"""Execute the documented image smoke check with synthetic command outcomes."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

DOC = Path(__file__).parents[2] / "docs/infrastructure/beaker.md"


@pytest.mark.parametrize(
    ("failure", "succeeds"),
    [
        ("", True),
        ("fetch", False),
        ("checkout", False),
        ("sync", False),
        ("dirty", False),
        ("status_before_sync", False),
        ("status_after_sync", False),
    ],
)
def test_image_smoke_check_stops_on_failure(failure: str, succeeds: bool) -> None:
    section = DOC.read_text().split("## Verifying your setup", 1)[1]
    block = section.split("```bash\n", 1)[1].split("```", 1)[0]
    arguments = shlex.split(block)
    script = arguments[arguments.index("-c") + 1]
    # Keep execution local: the documented shell still controls error handling.
    commands = r"""
cd() { return 0; }
git() {
    if [ "$1" = status ] && [ "$FAILURE" = dirty ]; then
        echo ' M uv.lock'
    elif [ "$1" = status ] && [ "$FAILURE" = "status_${SYNC_STAGE:-before_sync}" ]; then
        return 42
    elif [ "$1" = "$FAILURE" ]; then
        return 42
    fi
}
uv() {
    if [ "$1" = "$FAILURE" ]; then
        return 42
    elif [ "$1" = sync ]; then
        SYNC_STAGE=after_sync
    elif [ "$1" = run ]; then
        echo IMPORT_REACHED
    fi
}
"""
    result = subprocess.run(
        ["bash", "-c", commands + script],
        text=True,
        capture_output=True,
        env={**os.environ, "FAILURE": failure},
        check=False,
    )
    assert (result.returncode == 0) is succeeds, result.stderr
    assert ("IMPORT_REACHED" in result.stdout) is succeeds


@pytest.fixture
def isolated_env(tmp_path: Path) -> dict[str, str]:
    """Keep Git configuration and uv dependencies local to the synthetic project."""
    env = {
        **os.environ,
        "GIT_CONFIG_SYSTEM": str(tmp_path / "gitconfig"),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_COUNT": "0",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/bin/false",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
        "UV_OFFLINE": "1",
        "UV_NO_CONFIG": "1",
        "UV_PYTHON": sys.executable,
        "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
    }
    for key in ("GIT_CONFIG_NOSYSTEM", "UV_PROJECT_ENVIRONMENT"):
        env.pop(key, None)
    return env


def test_image_smoke_check_executes_fetched_revision(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    checkout = tmp_path / "checkout"
    result_file = tmp_path / "executed-revision"
    env = {**isolated_env, "RESULT_PATH": str(result_file)}

    def git(*args: str, cwd: Path = source) -> str:
        return subprocess.run(
            ["git", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
            cwd=cwd,
            env=env,
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()

    git("init", "--initial-branch=main")
    (source / ".gitignore").write_text(".venv/\n__pycache__/\n")
    (source / "pyproject.toml").write_text(
        '[project]\nname = "beaker-smoke-fixture"\nversion = "0.0.0"\n'
        f'requires-python = ">={sys.version_info.major}.{sys.version_info.minor}"\n'
        "dependencies = []\n"
    )
    (source / "regrex.py").write_text(
        'import os\nfrom pathlib import Path\nPath(os.environ["RESULT_PATH"]).write_text("main")\n'
    )
    (source / "torch.py").write_text('__version__ = "synthetic-main"\n')
    subprocess.run(["uv", "lock"], cwd=source, env=env, capture_output=True, check=True)
    git("add", ".")
    git("commit", "-m", "Synthetic main revision")
    git("branch", "dev")
    git("clone", "--branch", "main", str(source), str(checkout))
    git("checkout", "dev")
    module = source / "regrex.py"
    module.write_text(module.read_text().replace('write_text("main")', 'write_text("dev")'))
    (source / "torch.py").write_text('__version__ = "synthetic-dev"\n')
    git("add", ".")
    git("commit", "-m", "Synthetic dev revision after clone")
    expected_commit = git("rev-parse", "HEAD")
    assert git("rev-parse", "origin/dev", cwd=checkout) != expected_commit

    section = DOC.read_text().split("## Verifying your setup", 1)[1]
    block = section.split("```bash\n", 1)[1].split("```", 1)[0]
    arguments = shlex.split(block)
    script = arguments[arguments.index("-c") + 1].replace("/work/RegRex", shlex.quote(str(checkout)))
    result = subprocess.run(
        ["bash", "-c", script],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert git("rev-parse", "HEAD", cwd=checkout) == expected_commit
    assert git("status", "--porcelain", cwd=checkout) == ""
    assert result_file.read_text() == "dev"
    assert result.stdout.splitlines()[-1] == "synthetic-dev"
