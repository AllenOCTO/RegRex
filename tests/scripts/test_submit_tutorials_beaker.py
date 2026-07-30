"""Tests for scripts/submit_tutorials_beaker.py."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).parents[2] / "scripts" / "submit_tutorials_beaker.py"
SPEC = importlib.util.spec_from_file_location("submit_tutorials_beaker", SCRIPT_PATH)
assert SPEC and SPEC.loader
submit_tutorials_beaker = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = submit_tutorials_beaker
SPEC.loader.exec_module(submit_tutorials_beaker)


def _config(commit_sha: str = "a" * 40):
    return submit_tutorials_beaker.BeakerTutorialConfig(
        repository="AllenOCTO/RegRex",
        commit_sha=commit_sha,
        organization="ai1",
        workspace="ai1/RegRex-CI",
        budget="ai1/octo.ai",
        image="ai1-fab/cuda12.8-dev-ubuntu22.04-notorch",
        clusters=("ai1/octo.ai-aws-g6e",),
        gpu_count=1,
    )


def test_build_task_command_uses_mounted_source_archive() -> None:
    command = submit_tutorials_beaker.build_task_command(_config())

    assert "tar --extract --file /source/regrex-source.tar" in command
    assert "execute --execution cpu" in command
    assert "MPLBACKEND=module://matplotlib_inline.backend_inline" in command
    assert "--artifacts-dir /output/tutorial-files" in command
    assert "execute --execution gpu" in command
    assert command.index("execute --execution cpu") < command.index("execute --execution gpu")
    assert "REGREX_TUTORIAL_OUTPUT_DIR=/output/tutorial-files" in command
    assert "ENABLE_GIT_REVISION_DATE=false" in command
    assert "uv sync --group docs --group notebooks" in command
    assert "TOKEN" not in command
    assert "git clone" not in command
    assert "github.com" not in command


def test_beaker_client_overrides_include_organization() -> None:
    assert submit_tutorials_beaker._beaker_client_overrides(_config()) == {
        "default_org": "ai1",
        "default_workspace": "ai1/RegRex-CI",
    }


def test_validate_config_rejects_workspace_from_another_organization() -> None:
    config = replace(_config(), organization="ai2")

    with pytest.raises(ValueError, match="workspace organization"):
        submit_tutorials_beaker.validate_config(config)


def test_build_task_command_rejects_non_sha_ref() -> None:
    with pytest.raises(ValueError, match="SHA"):
        submit_tutorials_beaker.build_task_command(_config("feat/tutorials"))


def test_main_requires_source_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "submit_tutorials_beaker.py",
            "--commit-sha",
            "a" * 40,
            "--organization",
            "ai1",
            "--workspace",
            "ai1/RegRex-CI",
            "--budget",
            "ai1/octo.ai",
            "--image",
            "ai1-fab/cuda12.8-dev-ubuntu22.04-notorch",
            "--cluster",
            "ai1/octo.ai-aws-g6e",
        ],
    )

    with pytest.raises(ValueError, match="source-archive"):
        submit_tutorials_beaker.main()


def test_gpu_count_comes_from_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "tutorials:\n  - execution: cpu\n  - execution: gpu\n    gpu_count: 1\n  - execution: gpu\n    gpu_count: 2\n"
    )

    assert submit_tutorials_beaker.gpu_count_from_manifest(manifest) == 2


def test_result_destination_rejects_parent_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        submit_tutorials_beaker._result_destination(tmp_path, "../secret")
