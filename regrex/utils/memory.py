"""Fail-fast checks that an allocation fits in the memory this process can actually use.

Inside containers (Beaker, Kubernetes, Docker) ``psutil.virtual_memory()`` reports the host's
free memory, not the container's limit, so the cgroup limit is read as well. The usable amount
is the smallest of the host's available memory and every enclosing cgroup's headroom.
"""

from __future__ import annotations

from pathlib import Path
from typing import NoReturn

import psutil

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

CGROUP_ROOT = Path("/sys/fs/cgroup")
PROC_SELF_CGROUP = Path("/proc/self/cgroup")


def _fail(message: str) -> NoReturn:
    logger.error(message)
    raise MemoryError(message)


def _read_int(path: Path) -> int | None:
    """Integer file content, or ``None`` when absent, unreadable or unlimited (``max``)."""
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def _reclaimable_bytes(stat_path: Path, key: str) -> int:
    """Page cache the kernel reclaims before enforcing the limit (``inactive_file``)."""
    try:
        lines = stat_path.read_text().splitlines()
    except OSError:
        return 0
    for line in lines:
        name, _, value = line.partition(" ")
        if name == key and value.strip().isdigit():
            return int(value)
    return 0


def _cgroup_v2_dirs(cgroup_root: Path, proc_cgroup: Path) -> list[Path]:
    """This process's cgroup v2 directory and its ancestors, innermost first."""
    try:
        lines = proc_cgroup.read_text().splitlines()
    except OSError:
        return []
    relative = next((line[3:] for line in lines if line.startswith("0::")), None)
    if relative is None:
        return []
    current = cgroup_root / relative.lstrip("/")
    dirs = [current, *current.parents]
    return [d for d in dirs if d == cgroup_root or cgroup_root in d.parents]


def cgroup_headroom_bytes(cgroup_root: Path = CGROUP_ROOT, proc_cgroup: Path = PROC_SELF_CGROUP) -> int | None:
    """Bytes left before the tightest enclosing cgroup memory limit, or ``None`` when unlimited.

    Usage excludes inactive page cache, which the kernel reclaims before enforcing the limit.
    Supports cgroup v2 (``memory.max``) and v1 (``memory/memory.limit_in_bytes``).
    """
    headrooms: list[int] = []
    for directory in _cgroup_v2_dirs(cgroup_root, proc_cgroup):
        limit = _read_int(directory / "memory.max")
        usage = _read_int(directory / "memory.current")
        if limit is not None and usage is not None:
            usage -= _reclaimable_bytes(directory / "memory.stat", "inactive_file")
            headrooms.append(limit - max(usage, 0))
    v1 = cgroup_root / "memory"
    limit = _read_int(v1 / "memory.limit_in_bytes")
    usage = _read_int(v1 / "memory.usage_in_bytes")
    # cgroup v1 reports "no limit" as a huge sentinel rather than "max".
    if limit is not None and usage is not None and limit < psutil.virtual_memory().total:
        usage -= _reclaimable_bytes(v1 / "memory.stat", "total_inactive_file")
        headrooms.append(limit - max(usage, 0))
    return max(min(headrooms), 0) if headrooms else None


def available_memory_bytes() -> int:
    """Memory this process can allocate: host availability capped by any cgroup headroom."""
    available = int(psutil.virtual_memory().available)
    headroom = cgroup_headroom_bytes()
    return available if headroom is None else min(available, headroom)


def _format_bytes(n_bytes: int) -> str:
    if n_bytes >= 1e9:
        return f"{n_bytes / 1e9:.1f} GB"
    return f"{n_bytes / 1e6:.1f} MB" if n_bytes >= 1e6 else f"{n_bytes:,} bytes"


def require_memory(n_bytes: int, *, what: str, remedy: str) -> None:
    """Raise ``MemoryError`` before allocating ``n_bytes`` that would not fit.

    Args:
        n_bytes: Estimated peak allocation of the operation.
        what: The operation and result shape, for example ``"[human] Data.seq() for 50,000 x 2114 int64"``.
        remedy: What the caller can do instead, for example ``"select fewer sequences"``.
    """
    available = available_memory_bytes()
    if n_bytes > available:
        _fail(
            f"{what} needs about {_format_bytes(n_bytes)}, but only {_format_bytes(available)} is available "
            f"to this process; {remedy}."
        )
