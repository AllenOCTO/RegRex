"""Fail-fast checks that an allocation fits in the memory this process can actually use.

Inside containers (Beaker, Kubernetes, Docker) ``psutil.virtual_memory()`` reports the host's
free memory, not the container's limit, so the cgroup limit is read as well. The usable amount
is the smallest of the host's available memory and each detected enclosing cgroup's headroom.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import NoReturn

import psutil

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

CGROUP_ROOT = Path("/sys/fs/cgroup")
PROC_SELF_CGROUP = Path("/proc/self/cgroup")
PROC_SELF_MOUNTINFO = Path("/proc/self/mountinfo")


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


def _cgroup_v2_dirs(cgroup_root: Path, proc_cgroup: Path, proc_mountinfo: Path) -> list[Path]:
    """This process's cgroup v2 directory and its ancestors, innermost first."""
    try:
        lines = proc_cgroup.read_text().splitlines()
    except OSError:
        return []
    relative = next((line[3:] for line in lines if line.startswith("0::")), None)
    if relative is None:
        return []
    try:
        mounts = proc_mountinfo.read_text().splitlines()
    except OSError:
        mounts = None
    if mounts is not None:
        return _mounted_cgroup_dirs(Path(relative), mounts, "cgroup2")
    current = cgroup_root / relative.lstrip("/")
    dirs = [current, *current.parents]
    return [d for d in dirs if d == cgroup_root or cgroup_root in d.parents]


def _cgroup_v1_dirs(proc_cgroup: Path, proc_mountinfo: Path) -> list[Path]:
    """Map memory-controller membership to visible mounts, including their ancestors."""
    try:
        memberships = proc_cgroup.read_text().splitlines()
        mounts = proc_mountinfo.read_text().splitlines()
    except OSError:
        return []
    membership = None
    for line in memberships:
        fields = line.split(":", 2)
        if len(fields) == 3 and "memory" in fields[1].split(","):
            membership = Path(fields[2])
            break
    if membership is None:
        return []
    return _mounted_cgroup_dirs(membership, mounts, "cgroup")


def _mounted_cgroup_dirs(membership: Path, mounts: list[str], filesystem_type: str) -> list[Path]:
    """Map membership through matching mount roots and stop at each visible mount."""
    directories: list[Path] = []
    for line in mounts:
        before, _, after = line.partition(" - ")
        fields, filesystem = before.split(), after.split()
        if len(fields) < 5 or len(filesystem) < 3:
            continue
        if filesystem[0] != filesystem_type:
            continue
        if filesystem_type == "cgroup" and "memory" not in filesystem[2].split(","):
            continue
        # mountinfo escapes spaces, tabs, newlines and backslashes as octal sequences.
        root, mount = (Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), text)) for text in fields[3:5])
        if not membership.is_relative_to(root):
            continue
        current = mount / membership.relative_to(root)
        directories.extend(d for d in (current, *current.parents) if d == mount or mount in d.parents)
    return directories


def cgroup_headroom_bytes(cgroup_root: Path = CGROUP_ROOT, proc_cgroup: Path = PROC_SELF_CGROUP) -> int | None:
    """Bytes left before the tightest enclosing cgroup memory limit, or ``None`` when unlimited.

    Usage excludes inactive page cache, which the kernel reclaims before enforcing the limit.
    Supports cgroup v2 (``memory.max``) and v1 (``memory.limit_in_bytes``).
    Process membership and mountinfo locate the visible memory hierarchy in both versions.
    """
    headrooms: list[int] = []
    for directory in _cgroup_v2_dirs(cgroup_root, proc_cgroup, PROC_SELF_MOUNTINFO):
        limit = _read_int(directory / "memory.max")
        usage = _read_int(directory / "memory.current")
        if limit is not None and usage is not None:
            usage -= _reclaimable_bytes(directory / "memory.stat", "inactive_file")
            headrooms.append(limit - max(usage, 0))
    for directory in _cgroup_v1_dirs(proc_cgroup, PROC_SELF_MOUNTINFO):
        limit = _read_int(directory / "memory.limit_in_bytes")
        usage = _read_int(directory / "memory.usage_in_bytes")
        # cgroup v1 reports "no limit" as a huge sentinel rather than "max".
        if limit is not None and usage is not None and limit < psutil.virtual_memory().total:
            usage -= _reclaimable_bytes(directory / "memory.stat", "total_inactive_file")
            headrooms.append(limit - max(usage, 0))
    return max(min(headrooms), 0) if headrooms else None


def available_memory_bytes() -> int:
    """Estimated available memory: host availability capped by detected cgroup headroom."""
    available = int(psutil.virtual_memory().available)
    headroom = cgroup_headroom_bytes()
    return available if headroom is None else min(available, headroom)


def _format_bytes(n_bytes: int) -> str:
    if n_bytes >= 1e9:
        return f"{n_bytes / 1e9:.1f} GB"
    return f"{n_bytes / 1e6:.1f} MB" if n_bytes >= 1e6 else f"{n_bytes:,} bytes"


def require_memory(n_bytes: int, *, what: str, remedy: str) -> None:
    """Raise ``MemoryError`` before allocating ``n_bytes`` that would not fit.

    This is a best-effort snapshot, not a guarantee against running out of memory;
    other processes and unbudgeted library allocations can consume additional memory.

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
