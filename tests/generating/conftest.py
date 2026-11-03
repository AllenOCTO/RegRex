"""Keep generation artifacts local to the test that produces them."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_generation_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An omitted output_path must not share the worktree with another worker."""
    monkeypatch.chdir(tmp_path)
