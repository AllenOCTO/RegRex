"""Fail unless PyTorch can use the GPUs a Beaker test job was given.

`nvidia-smi` succeeds whenever the driver sees the devices, even when PyTorch cannot initialize
CUDA. The GPU test job runs this check in the same environment as pytest before any test, so a
run cannot pass while the CUDA tests skip and the training fits fall back to the CPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.distributed as dist

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

_PROBE_VALUES = 4
_MIB = 1024 * 1024


def check_gpus(expected_devices: int) -> list[str]:
    """Return one `name, memory` line per expected CUDA device after allocating on each.

    Raise `RuntimeError` when CUDA cannot initialize, fewer devices are usable, NCCL is missing or a
    device fails a small arithmetic probe.
    """
    if expected_devices < 1:
        logger.error("At least one GPU must be expected, got %d", expected_devices)
        raise ValueError("At least one GPU must be expected")
    if not torch.cuda.is_available():
        logger.error(
            "PyTorch cannot initialize CUDA; torch %s built for CUDA %s", torch.__version__, torch.version.cuda
        )
        raise RuntimeError("PyTorch cannot initialize CUDA")
    found = torch.cuda.device_count()
    if found < expected_devices:
        logger.error("PyTorch sees %d CUDA device(s), %d expected", found, expected_devices)
        raise RuntimeError(f"PyTorch sees {found} CUDA device(s), {expected_devices} expected")
    if not dist.is_nccl_available():
        logger.error("torch.distributed has no NCCL backend")
        raise RuntimeError("torch.distributed has no NCCL backend")
    lines = []
    for index in range(expected_devices):
        device = torch.device("cuda", index)
        values = torch.arange(_PROBE_VALUES, dtype=torch.float32, device=device)
        total = (values * 2).sum().item()
        expected_total = float(_PROBE_VALUES * (_PROBE_VALUES - 1))
        if total != expected_total:
            logger.error("Arithmetic probe on %s returned %s, expected %s", device, total, expected_total)
            raise RuntimeError(f"Arithmetic probe on {device} returned {total}, expected {expected_total}")
        properties = torch.cuda.get_device_properties(index)
        lines.append(f"{properties.name}, {properties.total_memory // _MIB} MiB")
        logger.info("Usable CUDA device %d: %s", index, lines[-1])
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gpu-count", type=int, required=True, help="Number of CUDA devices the job must be able to use"
    )
    parser.add_argument("--gpu-info-file", type=Path, help="Where to write one `name, memory` line per checked device")
    args = parser.parse_args()
    lines = check_gpus(args.gpu_count)
    if args.gpu_info_file is not None:
        args.gpu_info_file.write_text("".join(f"{line}\n" for line in lines))


if __name__ == "__main__":
    main()
