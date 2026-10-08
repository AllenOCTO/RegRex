"""Dataset stores held in this process's memory, for data that was never saved.

Each store lives at its own ``memory://regrex-<uuid>.zarr`` URL in fsspec's in-process memory
filesystem, so the regular store readers and writers work on it unchanged. The store is deleted
when its :class:`MemoryStore` handle is garbage collected; every object reading the store must
hold the handle. The memory filesystem is per process, so a handle cannot be pickled.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, NoReturn
from uuid import uuid4

import fsspec
import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.data.annotation_access import publish_frame
from regrex.data.annotations import (
    GEOMETRY_VARIABLES,
    ROLE_SPLIT,
    ROLE_STRAND,
    SEQUENCES,
    TRACKS,
    AnnotationAxis,
    AxisName,
    Role,
    VariableInfo,
    from_frame,
    get_axis,
    strand_variable,
)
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


_NO_ROLES: Mapping[str, Role] = MappingProxyType({})


def _declared_roles(
    roles: object, frame: pd.DataFrame, axis: AnnotationAxis, role: Role, *, argument: str, label: str
) -> dict[str, Role]:
    """Validate ``{column: role}`` declarations on a supplied table; values are checked on publication.

    The ID column and coordinates cannot take a role: coordinate roles are implied by their names.
    """
    if not isinstance(roles, Mapping):
        _fail(
            TypeError,
            f"{label}: {argument} must map {axis.name} column names to {role!r}; got {type(roles).__name__}. "
            "Omit it to declare no roles.",
        )
    for name, declared in roles.items():
        if not isinstance(name, str):
            _fail(TypeError, f"{label}: {argument} keys must be column names; got {name!r}.")
        if declared != role:
            _fail(ValueError, f"{label}: {argument}[{name!r}] must be {role!r}; got {declared!r}.")
        if name == axis.id_name or name in axis.coordinates:
            _fail(
                ValueError,
                f"{label}: {argument} cannot declare {name!r}; the ID column has no role and coordinate "
                "roles are implied.",
            )
        # Exact label match: a stringified alias of a non-string label would not resolve later.
        if name not in frame.columns:
            _fail(ValueError, f"{label}: {argument} names {name!r}, which is not a {axis.name} column.")
    return dict.fromkeys(sorted(roles), role)


def _supplied_variables(
    frame: pd.DataFrame, axis: AnnotationAxis, roles: Mapping[str, Role]
) -> dict[str, VariableInfo]:
    """Provenance-only descriptions for caller columns plus declared roles; coordinates get canonical ones."""
    skipped = {axis.id_name, *axis.coordinates}
    return {
        str(name): VariableInfo(f"Column {name!r} supplied to Data.from_arrays.", role=roles.get(str(name)))
        for name in frame.columns
        if name not in skipped
    }


def _require_target_arguments(
    targets: Mapping[str, npt.NDArray[np.generic]] | None,
    tracks: pd.DataFrame | None,
    target_metadata: Mapping[str, TargetMetadata] | None,
    track_roles: Mapping[str, Role],
    *,
    label: str,
) -> None:
    """Fail when target-bearing and target-free arguments are mixed; ``targets=None`` is the only target-free route.

    An empty mapping is a malformed target set, never a switch to sequence-only data.
    """
    if targets is None:
        stray = {
            "tracks": tracks is not None,
            "target_metadata": target_metadata is not None,
            "track_roles": track_roles is not _NO_ROLES,
        }
        given = [name for name, present in stray.items() if present]
        if given:
            _fail(
                ValueError,
                f"{label}: {given} describe measured targets, but no targets were supplied. Omit them for "
                "sequence-only data, or pass targets.",
            )
        return
    missing = [name for name, value in (("tracks", tracks), ("target_metadata", target_metadata)) if value is None]
    if missing:
        _fail(
            ValueError,
            f"{label}: targets need {missing} (an explicit track_id table and each target's kind). "
            "Omit targets to build sequence-only data.",
        )


def build_memory_store(
    seq: npt.NDArray[np.generic],
    targets: Mapping[str, npt.NDArray[np.generic]] | None,
    *,
    tracks: pd.DataFrame | None,
    sequences: pd.DataFrame,
    species: str,
    target_metadata: Mapping[str, TargetMetadata] | None,
    duplicate_sequence_policy: Literal["auto", "allow", "reject"] = "auto",
    sequence_roles: Mapping[str, Role] = _NO_ROLES,
    track_roles: Mapping[str, Role] = _NO_ROLES,
    label: str = "In-memory dataset",
) -> MemoryStore:
    """Validate and publish a dataset in RAM, removing partial writes on failure.

    Inputs use the stored contract: integer DNA ``(N, L)``, named targets
    ``(N, output_bins, C)``, and annotation tables aligned to those axes. ``targets=None``
    deliberately builds a sequence-only species: ``tracks``, ``target_metadata`` and ``track_roles``
    must then be omitted, and no target, tracks annotation or output axis is created. ``sequence_roles``
    declares ``{column: "split"}`` on the sequences table and ``track_roles`` at most one
    ``{column: "strand"}`` on the tracks table; roles are never inferred from names, and the
    sequences table may not use the loader-reserved geometry names.
    The returned owner must stay alive for as long as any reader uses its URL.
    Caller arrays and tables are not mutated or retained by the store.
    """
    if not isinstance(species, str) or not species.strip():
        _fail(ValueError, f"{label} needs a non-empty species label; got {species!r}.")
    label = f"[{species}] {label}"
    _require_target_arguments(targets, tracks, target_metadata, track_roles, label=label)
    tables: dict[AxisName, pd.DataFrame] = {"sequences": sequences}
    if tracks is not None:
        tables = {"tracks": tracks, **tables}
    for axis, frame in tables.items():
        if not isinstance(frame, pd.DataFrame):
            _fail(TypeError, f"{label}: {axis} must be a pandas DataFrame; got {type(frame).__name__}.")
    reserved = [name for name in GEOMETRY_VARIABLES if name in {str(column) for column in sequences.columns}]
    if reserved:
        _fail(
            ValueError,
            f"{label}: sequences columns {reserved} use names reserved for stored loader geometry "
            f"{list(GEOMETRY_VARIABLES)}; rename them.",
        )
    roles: dict[AxisName, dict[str, Role]] = {
        "sequences": _declared_roles(
            sequence_roles, sequences, SEQUENCES, ROLE_SPLIT, argument="sequence_roles", label=label
        ),
    }
    if tracks is not None:
        roles["tracks"] = _declared_roles(track_roles, tracks, TRACKS, ROLE_STRAND, argument="track_roles", label=label)
        strand_variable(roles["tracks"], TRACKS, label=f"{label} track_roles")
    # Validate the tables under the stored rules before any write; publication repeats this.
    described: dict[AxisName, dict[str, VariableInfo]] = {}
    for axis, frame in tables.items():
        schema = get_axis(axis)
        described[axis] = _supplied_variables(frame, schema, roles[axis])
        from_frame(
            frame,
            schema,
            label=annotation_label(species, axis),
            description=f"{axis.capitalize()} supplied to Data.from_arrays.",
            variables=described[axis],
        )
    ids = list(sequences[SEQUENCES.id_name])
    n_rows = validate_sequence_input(seq, ids=ids, label=label)
    target_arrays = {} if targets is None else targets
    if targets is not None:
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
        seq.nbytes + sum(array.nbytes for array in target_arrays.values()),
        what=f"{label} storing {len(seq)} sequences and {len(target_arrays)} target array(s)",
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
        if target_metadata is not None:
            publish_target_metadata(store.url, species, target_metadata)
    except Exception:
        logger.error(f"{label}: the inputs were rejected while building the in-memory store {store.url}.")
        store.close()
        raise
    return store
