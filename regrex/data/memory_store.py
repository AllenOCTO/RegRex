"""Dataset stores held in this process's memory, for data that was never saved.

Each store lives at its own ``memory://regrex-<uuid>.zarr`` URL in fsspec's in-process memory
filesystem, so the regular store readers and writers work on it unchanged. The store is deleted
when its :class:`MemoryStore` handle is garbage collected; every object reading the store must
hold the handle. The memory filesystem is per process, so a handle cannot be pickled.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping, Sequence
from typing import Literal, NoReturn
from uuid import uuid4

import fsspec
import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.data.annotation_access import publish_frame
from regrex.data.annotations import SEQUENCES, AxisName, from_frame, get_axis
from regrex.data.dataset_store import (
    annotation_label,
    validate_sequence_input,
    validate_target_inputs,
    write_species_arrays,
)
from regrex.data.target_storage import TargetMetadata, publish_target_metadata
from regrex.utils.logger import setup_logger
from regrex.utils.memory import require_memory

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


_PRODUCED_BY = "regrex.api.Data.from_arrays"


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def _supplied_descriptions(frame: pd.DataFrame, id_name: str, coordinates: Sequence[str]) -> dict[str, str]:
    """Provenance-only descriptions for caller columns; coordinates get canonical ones."""
    skipped = {id_name, *coordinates}
    return {
        str(name): f"Column {name!r} supplied to Data.from_arrays." for name in frame.columns if name not in skipped
    }


def build_memory_store(
    seq: npt.NDArray[np.generic],
    targets: Mapping[str, npt.NDArray[np.generic]],
    *,
    tracks: pd.DataFrame,
    sequences: pd.DataFrame,
    species: str,
    target_metadata: Mapping[str, TargetMetadata],
    duplicate_sequence_policy: Literal["auto", "allow", "reject"] = "auto",
    label: str = "In-memory dataset",
) -> MemoryStore:
    """Validate and publish a dataset in RAM, removing partial writes on failure.

    Inputs use the stored contract: integer DNA ``(N, L)``, named targets
    ``(N, output_bins, C)``, and annotation tables aligned to those axes.
    The returned owner must stay alive for as long as any reader uses its URL.
    Caller arrays and tables are not mutated or retained by the store.
    """
    if not isinstance(species, str) or not species.strip():
        _fail(ValueError, f"{label} needs a non-empty species label; got {species!r}.")
    label = f"[{species}] {label}"
    tables: dict[AxisName, pd.DataFrame] = {"tracks": tracks, "sequences": sequences}
    for axis, frame in tables.items():
        if not isinstance(frame, pd.DataFrame):
            _fail(TypeError, f"{label}: {axis} must be a pandas DataFrame; got {type(frame).__name__}.")
    # Validate the tables under the stored rules before any write; publication repeats this.
    described: dict[AxisName, dict[str, str]] = {}
    for axis, frame in tables.items():
        schema = get_axis(axis)
        described[axis] = _supplied_descriptions(frame, schema.id_name, list(schema.coordinates))
        from_frame(
            frame,
            schema,
            label=annotation_label(species, axis),
            description=f"{axis.capitalize()} supplied to Data.from_arrays.",
            variables=described[axis],
        )
    ids = list(sequences[SEQUENCES.id_name])
    n_rows = validate_sequence_input(seq, ids=ids, label=label)
    validate_target_inputs(targets, n_rows=n_rows, label=label)
    if not isinstance(target_metadata, Mapping):
        _fail(TypeError, f"{label}: target_metadata must map each target array name to its metadata.")
    missing = [name for name in targets if name not in target_metadata]
    unexpected = [name for name in target_metadata if name not in targets]
    if missing or unexpected:
        _fail(
            ValueError,
            f"{label}: target_metadata must describe exactly the target arrays {list(targets)}; "
            f"missing {missing}, unexpected {unexpected}.",
        )
    require_memory(
        seq.nbytes + sum(array.nbytes for array in targets.values()),
        what=f"{label} storing {len(seq)} sequences and {len(targets)} target array(s)",
        remedy="pass fewer rows, or build a stored dataset on disk and open it with Data(path)",
    )

    store = MemoryStore()
    try:
        write_species_arrays(store.url, species, seq=seq, targets=targets, ids=ids)
        for axis, frame in tables.items():
            publish_frame(
                store.url,
                species,
                axis,
                frame,
                description=f"{axis.capitalize()} supplied to Data.from_arrays.",
                variables=described[axis],
                produced_by=_PRODUCED_BY,
                duplicate_sequence_policy=duplicate_sequence_policy if axis == "sequences" else None,
            )
        publish_target_metadata(store.url, species, target_metadata)
    except Exception:
        logger.error(f"{label}: the inputs were rejected while building the in-memory store {store.url}.")
        store.close()
        raise
    return store
