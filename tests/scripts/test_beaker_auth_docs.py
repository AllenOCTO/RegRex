"""Execute the documented image smoke check with synthetic command outcomes."""

import os
import shlex
import subprocess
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
