"""Available-memory estimation, including container cgroup limits, and the fail-fast guard."""

from pathlib import Path
from types import SimpleNamespace

import pytest

import regrex.utils.memory as memory


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _v2_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, levels: dict[str, tuple[str, int, int]]
) -> tuple[Path, Path]:
    """Fake cgroup v2 root with ``{relative dir: (memory.max, memory.current, inactive_file)}``."""
    root = tmp_path / "cgroup"
    for relative, (limit, current, inactive) in levels.items():
        directory = root / relative
        _write(directory / "memory.max", f"{limit}\n")
        _write(directory / "memory.current", f"{current}\n")
        _write(directory / "memory.stat", f"anon 1\ninactive_file {inactive}\n")
    proc = tmp_path / "proc_cgroup"
    _write(proc, "0::/job/task\n")
    mountinfo = tmp_path / "mountinfo"
    _write(mountinfo, f"25 20 0:23 / {root} rw - cgroup2 cgroup rw\n")
    monkeypatch.setattr(memory, "PROC_SELF_MOUNTINFO", mountinfo)
    return root, proc


def test_cgroup_v2_headroom_excludes_reclaimable_cache_and_skips_unlimited_levels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, proc = _v2_tree(
        tmp_path, monkeypatch, {"job": ("1000000", 600_000, 100_000), "job/task": ("max", 500_000, 0)}
    )

    assert memory.cgroup_headroom_bytes(root, proc) == 500_000


def test_cgroup_v2_headroom_uses_the_tightest_enclosing_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, proc = _v2_tree(
        tmp_path, monkeypatch, {"job": ("1000000", 600_000, 100_000), "job/task": ("800000", 500_000, 0)}
    )

    assert memory.cgroup_headroom_bytes(root, proc) == 300_000


@pytest.mark.parametrize("parent_limit, expected", [("1000000", 300_000), ("700000", 100_000)])
def test_cgroup_v2_maps_a_mounted_subtree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parent_limit: str, expected: int
) -> None:
    root, proc = _v2_tree(tmp_path, monkeypatch, {"": (parent_limit, 600_000, 0), "task": ("800000", 500_000, 0)})
    mountinfo = tmp_path / "mountinfo"
    _write(mountinfo, f"25 20 0:23 /job {root} rw - cgroup2 cgroup rw\n")
    monkeypatch.setattr(memory, "PROC_SELF_MOUNTINFO", mountinfo)

    assert memory.cgroup_headroom_bytes(root, proc) == expected


def _v1_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    levels: dict[str, tuple[int, int, int]],
    *,
    mount_root: str = "/",
    membership: str = "/job/task",
) -> tuple[Path, Path]:
    root = tmp_path / "cgroup"
    mount = root / "memory controller"
    for relative, (limit, usage, inactive) in levels.items():
        directory = mount / relative
        _write(directory / "memory.limit_in_bytes", str(limit))
        _write(directory / "memory.usage_in_bytes", str(usage))
        _write(directory / "memory.stat", f"total_inactive_file {inactive}\n")
    proc, mountinfo = tmp_path / "proc_cgroup", tmp_path / "mountinfo"
    _write(proc, f"2:cpu,cpuacct:/other\n5:memory:{membership}\n")
    escaped_mount = str(mount).replace(" ", r"\040")
    _write(mountinfo, f"25 20 0:23 {mount_root} {escaped_mount} rw - cgroup cgroup rw,memory\n")
    monkeypatch.setattr(memory, "PROC_SELF_MOUNTINFO", mountinfo, raising=False)
    return root, proc


def test_cgroup_v1_headroom_and_unlimited_sentinel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, proc = _v1_tree(tmp_path, monkeypatch, {"": (2_000_000, 1_500_000, 500_000)}, membership="/")
    assert memory.cgroup_headroom_bytes(root, proc) == 1_000_000

    _write(root / "memory controller" / "memory.limit_in_bytes", "9223372036854771712\n")
    assert memory.cgroup_headroom_bytes(root, proc) is None


@pytest.mark.parametrize("parent_limit, expected", [(2**63 - 4096, 300_000), (600_000, 100_000)])
def test_cgroup_v1_uses_membership_and_tightest_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parent_limit: int, expected: int
) -> None:
    root, proc = _v1_tree(
        tmp_path,
        monkeypatch,
        {"": (2**63 - 4096, 600_000, 0), "job": (parent_limit, 600_000, 100_000), "job/task": (800_000, 500_000, 0)},
    )
    assert memory.cgroup_headroom_bytes(root, proc) == expected


def test_cgroup_v1_maps_a_mounted_subtree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, proc = _v1_tree(
        tmp_path,
        monkeypatch,
        {"": (1_000_000, 600_000, 0), "task": (800_000, 500_000, 0)},
        mount_root="/job",
    )
    assert memory.cgroup_headroom_bytes(root, proc) == 300_000


def test_no_cgroup_files_means_no_cgroup_limit(tmp_path: Path) -> None:
    assert memory.cgroup_headroom_bytes(tmp_path / "cgroup", tmp_path / "proc_cgroup") is None


def test_available_memory_is_capped_by_cgroup_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: SimpleNamespace(available=100, total=1000))
    monkeypatch.setattr(memory, "cgroup_headroom_bytes", lambda: 10)
    assert memory.available_memory_bytes() == 10

    monkeypatch.setattr(memory, "cgroup_headroom_bytes", lambda: None)
    assert memory.available_memory_bytes() == 100


def test_require_memory_raises_with_size_and_remedy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: 610_000_000)

    memory.require_memory(610_000_000, what="reading x", remedy="read less")
    with pytest.raises(MemoryError, match=r"reading x needs about 846\.0 MB, but only 610\.0 MB .*; read less\."):
        memory.require_memory(846_000_000, what="reading x", remedy="read less")


def test_small_sizes_are_reported_in_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: 179)

    with pytest.raises(MemoryError, match=r"needs about 180 bytes, but only 179 bytes"):
        memory.require_memory(180, what="reading x", remedy="read less")
