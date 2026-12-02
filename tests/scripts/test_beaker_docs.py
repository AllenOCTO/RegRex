"""Execute the documented image smoke check with synthetic command outcomes."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

DOC = Path(__file__).parents[2] / "docs/infrastructure/beaker.md"


@pytest.mark.parametrize(
    ("failure", "token", "succeeds"),
    [
        ("", "synthetic-token", True),
        ("", "synthetic-token\n", True),
        ("fetch", "synthetic-token", False),
        ("checkout", "synthetic-token", False),
        ("sync", "synthetic-token", False),
        ("dirty", "synthetic-token", False),
        ("status_before_sync", "synthetic-token", False),
        ("status_after_sync", "synthetic-token", False),
        ("", "", False),
    ],
)
def test_image_smoke_check_stops_on_failure(
    failure: str,
    token: str,
    succeeds: bool,
) -> None:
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
    elif [ "$1" = fetch ]; then
        test -n "${GITHUB_TOKEN:-}"
    fi
}
uv() {
    if [ "$1" = "$FAILURE" ]; then
        return 42
    elif [ "$1" = sync ]; then
        SYNC_STAGE=after_sync
    elif [ "$1" = run ]; then
        test -z "${GITHUB_TOKEN:-}" || return 43
        echo IMPORT_REACHED
    fi
}
"""
    result = subprocess.run(
        ["bash", "-c", commands + script],
        input=token,
        text=True,
        capture_output=True,
        env={**os.environ, "FAILURE": failure, "GITHUB_TOKEN": ""},
        check=False,
    )
    assert (result.returncode == 0) is succeeds, result.stderr
    assert ("IMPORT_REACHED" in result.stdout) is succeeds


@pytest.mark.parametrize("read_result", ["success", "failed", "empty", "partial_failure"])
def test_secret_copy_preserves_destination_on_read_failure(
    tmp_path: Path,
    read_result: str,
) -> None:
    section = DOC.read_text().split("Copy a rotated token", 1)[1]
    script = section.split("```bash\n", 1)[1].split("```", 1)[0]
    destination = tmp_path / "destination"
    destination.write_text("existing-synthetic-token")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    commands = r"""
beaker() {
    if [ "$2" = read ]; then
        case "$READ_RESULT" in
            success) printf %s replacement-synthetic-token ;;
            failed) return 42 ;;
            empty) return 0 ;;
            partial_failure) printf %s partial-token; return 42 ;;
        esac
    elif [ "$2" = write ]; then
        cat > "$DESTINATION"
    fi
}
"""
    result = subprocess.run(
        ["bash", "-c", commands + script],
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "READ_RESULT": read_result,
            "DESTINATION": str(destination),
            "TMPDIR": str(scratch),
        },
        check=False,
    )
    succeeds = read_result == "success"
    assert (result.returncode == 0) is succeeds, result.stderr
    expected = "replacement-synthetic-token" if succeeds else "existing-synthetic-token"
    assert destination.read_text() == expected
    assert list(scratch.iterdir()) == []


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
    for key in ("GIT_CONFIG_NOSYSTEM", "GITHUB_TOKEN", "UV_PROJECT_ENVIRONMENT"):
        env.pop(key, None)
    return env


def test_documented_credential_helper_protocol(
    tmp_path: Path,
    isolated_env: dict[str, str],
) -> None:
    text = DOC.read_text()
    start = text.index("    RUN printf '%s")
    end = text.index("    RUN mkdir -p /work", start)
    # Execute the recipe's installation and registration, redirecting only its path.
    helper = tmp_path / "git-credential-github-token"
    install = (
        text[start:end]
        .strip()
        .removeprefix("RUN ")
        .replace(
            "/usr/local/bin/git-credential-github-token",
            shlex.quote(str(helper)),
        )
    )
    subprocess.run(["bash", "-ec", install], env=isolated_env, check=True)
    env = {**isolated_env, "GITHUB_TOKEN": "synthetic-token"}
    github_request = "protocol=https\nhost=github.com\n\n"

    def credential(action: str, request: str, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "credential", action],
            input=request,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )

    result = credential("fill", github_request, env)
    assert result.returncode == 0, result.stderr
    assert "username=x-access-token\npassword=synthetic-token\n" in result.stdout
    for request, environment in [
        (github_request, isolated_env),
        ("protocol=https\nhost=example.invalid\n\n", env),
        ("protocol=http\nhost=github.com\n\n", env),
    ]:
        result = credential("fill", request, environment)
        assert result.returncode != 0
        assert "synthetic-token" not in result.stdout + result.stderr
    for action in ("store", "erase"):
        result = subprocess.run(
            [str(helper), action],
            input=github_request,
            env=isolated_env,
            text=True,
            capture_output=True,
            check=True,
        )
        assert result.stdout == ""
    request = "protocol=https\nhost=github.com\nusername=x-access-token\npassword=synthetic-token\n\n"
    assert credential("approve", request, env).returncode == 0
    assert credential("fill", github_request, isolated_env).returncode != 0
    assert credential("reject", request, env).returncode == 0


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
        "import os\nfrom pathlib import Path\n"
        'assert "GITHUB_TOKEN" not in os.environ\n'
        'Path(os.environ["RESULT_PATH"]).write_text("main")\n'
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
        input="synthetic-token",
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert git("rev-parse", "HEAD", cwd=checkout) == expected_commit
    assert git("status", "--porcelain", cwd=checkout) == ""
    assert result_file.read_text() == "dev"
    assert result.stdout.splitlines()[-1] == "synthetic-dev"
