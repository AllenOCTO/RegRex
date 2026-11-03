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
    elif [ "$1" = "$FAILURE" ]; then
        return 42
    elif [ "$1" = fetch ]; then
        test -n "${GITHUB_TOKEN:-}"
    fi
}
uv() {
    if [ "$1" = "$FAILURE" ]; then
        return 42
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
