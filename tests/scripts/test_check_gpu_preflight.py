"""Tests for the GPU preflight the Beaker test job runs before pytest."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

_MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "check_gpu_preflight.py"
_SPEC = importlib.util.spec_from_file_location("check_gpu_preflight", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
check_gpu_preflight = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check_gpu_preflight)


def test_rejects_non_positive_expectation() -> None:
    with pytest.raises(ValueError, match="At least one GPU"):
        check_gpu_preflight.check_gpus(0)


def test_fails_when_cuda_cannot_initialize(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="cannot initialize CUDA"):
        check_gpu_preflight.check_gpus(1)


def test_fails_when_fewer_devices_than_expected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="sees 1 CUDA device\\(s\\), 2 expected"):
        check_gpu_preflight.check_gpus(2)


def test_fails_without_nccl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(dist, "is_nccl_available", lambda: False)
    with pytest.raises(RuntimeError, match="no NCCL backend"):
        check_gpu_preflight.check_gpus(2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not dist.is_nccl_available(),
    reason="a usable CUDA device and NCCL are required",
)
def test_reports_each_usable_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lines = check_gpu_preflight.check_gpus(1)
    assert len(lines) == 1
    assert lines[0].endswith(" MiB")
    assert torch.cuda.get_device_name(0) in lines[0]

    info_file = tmp_path / "gpus.txt"
    monkeypatch.setattr(sys, "argv", ["check_gpu_preflight.py", "--gpu-count", "1", "--gpu-info-file", str(info_file)])
    check_gpu_preflight.main()
    assert info_file.read_text() == f"{lines[0]}\n"
