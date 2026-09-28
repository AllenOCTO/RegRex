"""Dataset stores held in this process's memory, for data that was never saved.

Each store lives at its own ``memory://regrex-<uuid>.zarr`` URL in fsspec's in-process memory
filesystem, so the regular store readers and writers work on it unchanged. The store is deleted
when its :class:`MemoryStore` handle is garbage collected; every object reading the store must
hold the handle. The memory filesystem is per process, so a handle cannot be pickled.
"""

from __future__ import annotations

import weakref
from typing import NoReturn
from uuid import uuid4

import fsspec

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _remove(path: str) -> None:
    filesystem = fsspec.filesystem("memory")
    if filesystem.exists(path):
        filesystem.rm(path, recursive=True)


class MemoryStore:
    """Owner of one in-memory dataset store; the store is removed when this handle is collected."""

    __slots__ = ("__weakref__", "_finalizer", "url")

    def __init__(self) -> None:
        path = f"/regrex-{uuid4().hex}.zarr"  # memory-filesystem path of memory://regrex-<uuid>.zarr
        self.url = f"memory:/{path}"
        self._finalizer = weakref.finalize(self, _remove, path)

    def __copy__(self) -> MemoryStore:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> MemoryStore:
        # Readers never write after construction, so copies share the one store.
        return self

    def __reduce__(self) -> NoReturn:
        message = (
            "In-memory Data (from Data.from_arrays) cannot be pickled or sent to another process, "
            "including DataLoader workers started with 'spawn'; build a stored dataset and open it "
            "with Data(path) instead."
        )
        logger.error(message)
        raise TypeError(message)

    def close(self) -> None:
        """Delete the store now instead of at garbage collection."""
        self._finalizer()
