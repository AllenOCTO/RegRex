"""Self-describing RegRex dataset format and one-call loader.

Current datasets are one Zarr store at schema version :data:`DATASET_SCHEMA_VERSION` (see
:mod:`regrex.data.dataset_store`). Each species group contains aligned ``seq``, ``target`` and
``id`` arrays and a registered ``tracks`` annotation, plus an optional ``sequences`` annotation (see
:mod:`regrex.data.annotations`). A species declared sequence-only
(:data:`~regrex.data.dataset_store.SEQUENCE_ONLY_ATTR`) has ``seq`` and ``id`` and no target or tracks.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import cast

import zarr

from regrex.data.annotations import (
    ROLE_ATTR,
    ROLE_SPLIT,
    InvalidAnnotationError,
    MissingAnnotationError,
    declared_target_invalidity,
    get_axis,
    strand_variable,
)
from regrex.data.dataset_store import (
    DATASET_SCHEMA_VERSION,
    SEQUENCE_ONLY_ATTR,
    AnnotationEntry,
    AnnotationInventory,
    AnnotationStatus,
    check_entry,
    is_sequence_only,
    model_input_length,
    open_store,
    read_inventory,
    require_present,
    target_array_names,
    validate_sequence_only_arrays,
    validate_species_arrays,
    variable_names,
)
from regrex.data.target_storage import read_target_metadata
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import path_exists, rglob, rjoin

logger = setup_logger(__name__)


def _variable_roles(root: zarr.Group, entry: AnnotationEntry | None) -> dict[str, object]:
    """Role attr of each registered annotation variable (``None`` when unset), from array attrs only.

    Reads each variable array's attrs directly off the Zarr group metadata -- the same cheap,
    metadata-only survey :func:`~regrex.data.dataset_store.variable_names` does -- rather than
    loading and validating the annotation's values.
    """
    if entry is None:
        return {}
    group = require_present(root, entry)
    dim = get_axis(entry.axis).dim
    return {name: group[name].attrs.get(ROLE_ATTR) for name in sorted(group.array_keys()) if name != dim}


def resolve_store_path(path: str | Path) -> str:
    """Resolve a dataset path to its Zarr store root.

    Accepts either the store itself (``.../foo.zarr``) or a directory containing exactly one
    ``*.zarr`` store. This keeps the loader tolerant of both a bare dataset directory and callers
    that already hold a store path directly.

    Args:
        path: A ``*.zarr`` store, or a directory containing exactly one.

    Returns:
        The resolved store path.

    Raises:
        FileNotFoundError: No ``*.zarr`` store found under a directory.
        ValueError: The directory contains more than one ``*.zarr`` store (ambiguous).
    """
    s = str(path)
    # A ``.zarr`` name is taken as a store even if broken, so ``zarr.open_group`` surfaces
    # the real error. Checking the name first also keeps remote store paths I/O-free.
    if s.rstrip("/").endswith(".zarr"):
        return s
    if path_exists(rjoin(s, "zarr.json")) or path_exists(rjoin(s, ".zgroup")):
        return s
    candidates = sorted(rglob(rjoin(s, "*.zarr")))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        msg = f"No Zarr store found at {s!r}: expected a '*.zarr' store or a directory containing one."
        logger.error(msg)
        raise FileNotFoundError(msg)
    msg = (
        f"Ambiguous dataset directory {s!r}: found {len(candidates)} '*.zarr' stores "
        f"{candidates}; pass the store path directly."
    )
    logger.error(msg)
    raise ValueError(msg)


def _frozen_metadata(metadata: Mapping[str, Mapping[str, object]]) -> Mapping[str, Mapping[str, object]]:
    return MappingProxyType({name: MappingProxyType(dict(entry)) for name, entry in metadata.items()})


@dataclass(frozen=True)
class SpeciesInfo:
    """Discovered metadata for one species group.

    Attributes:
        name: Species group name.
        n_samples: Number of windows ``N`` (``target`` axis 0).
        input_length: Model-input sequence length ``L``: the stored ``seq`` width minus the
            ``shift_pad`` flank recorded on each side (``0`` when the attr is absent).
        output_bins: Target bins per window (``target`` axis 1); ``None`` for a sequence-only
            species, which has no target geometry.
        n_tracks_data: Output tracks ``C`` in the stored target array (``target`` axis 2);
            ``None`` for a sequence-only species.
        target_arrays: Names of target arrays present (``target`` plus any ``target__*``); empty
            for a sequence-only species.
        sequence_variables: Variable names on the registered sequence annotation, or ``()`` when
            none is registered.
        n_tracks_anno: Row count of the registered tracks annotation. :func:`open_dataset`
            requires one per supervised species with ``n_tracks_anno == n_tracks_data``; ``None``
            for a sequence-only species (which has no tracks) and for instances built without a store.
        split_variables: Names of the sequence variables with role ``split`` -- the values
            ``split_config: {method: annotation, column: ...}`` can select -- or ``()`` when no
            sequence annotation is registered.
        target_metadata: Validated declared metadata (``kind``, categorical ``class_order``) per
            target array, from the group's ``regrex_target_metadata`` attr. Arrays without an
            entry are undeclared.
        strand_variable: Name of the tracks variable with role ``strand``, or ``None`` when no
            strandedness is declared.
        has_target_invalidity: Whether the sequence annotation declares all four geometry
            variables, so the loader emits a per-row ``target_mask``; always ``False`` without targets.
        sequence_only: Whether the species is declared sequence-only: it has sequences and IDs
            but no measured targets, tracks or target metadata.
    """

    name: str
    n_samples: int
    input_length: int
    output_bins: int | None
    n_tracks_data: int | None
    target_arrays: tuple[str, ...]
    sequence_variables: tuple[str, ...] = ()
    n_tracks_anno: int | None = None
    split_variables: tuple[str, ...] = ()
    target_metadata: Mapping[str, Mapping[str, object]] = field(default_factory=dict, hash=False)
    strand_variable: str | None = None
    has_target_invalidity: bool = False
    sequence_only: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_metadata", _frozen_metadata(self.target_metadata))

    def __getstate__(self) -> dict[str, object]:
        # MappingProxyType cannot be pickled; ship plain dicts and refreeze on load.
        state = dict(self.__dict__)
        state["target_metadata"] = {name: dict(entry) for name, entry in self.target_metadata.items()}
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self.__post_init__()

    @property
    def split_options(self) -> tuple[str, ...]:
        """Ways this species can be split for training: ``"chromosome"`` when the sequence
        annotation has coordinates (``split_config.method: chromosome``), then each split
        variable (``method: annotation`` with ``column``). Empty means it cannot be trained yet."""
        by_chromosome = ("chromosome",) if "chromosome" in self.sequence_variables else ()
        return by_chromosome + self.split_variables


@dataclass(frozen=True, repr=False)
class RegRexDataset:
    """Light, read-only handle describing a RegRex dataset's layout.

    Holds discovered metadata only (no open array handles), so it is cheap to create and
    safe to pass around. Use :meth:`describe` for a readable summary, or
    :meth:`regrex.data.zarr_dataset.SingleSpecieDataset.from_dataset_dir` to load samples.

    Attributes:
        store_path: Path to the resolved ``*.zarr`` store root.
        schema_version: Store schema version.
        species: Per-species discovered metadata.
        inventory: Registered annotation inventory.
    """

    store_path: str
    schema_version: int
    species: tuple[SpeciesInfo, ...]
    inventory: AnnotationInventory = field(default_factory=AnnotationInventory)

    @property
    def annotations(self) -> tuple[AnnotationEntry, ...]:
        """Annotations registered by this dataset."""
        return self.inventory.entries

    def verify_annotations(self) -> tuple[AnnotationStatus, ...]:
        """Apply the full verification contract to every registered annotation.

        Opens the store once and checks each entry through it, so callers decide when to pay
        the cost (dataset open, preview, or a pre-flight check) rather than paying it per sample.

        Returns:
            One :class:`~regrex.data.dataset_store.AnnotationStatus` per registered entry.
        """
        root = open_store(self.store_path)
        return tuple(check_entry(root, entry) for entry in self.inventory.entries)

    @property
    def species_names(self) -> list[str]:
        """Discovered species group names."""
        return [s.name for s in self.species]

    def describe(self) -> str:
        """Return a readable multi-line summary of the dataset layout."""
        lines = [
            f"RegRexDataset(schema_version={self.schema_version})",
            f"  store:  {self.store_path}",
            f"  registered annotations: {len(self.inventory.entries)}",
            f"  species ({len(self.species)}):",
        ]
        lines += [
            f"    [{e.axis}] {e.species}  rows={e.n_rows}  sha256={e.sha256[:12]}  {e.path}"
            for e in self.inventory.entries
        ]
        lines += [
            f"    {s.name}  N={s.n_samples}  "
            + ("sequence-only (no targets)  " if s.sequence_only else f"bins={s.output_bins}  C={s.n_tracks_data}  ")
            + f"targets={list(s.target_arrays)}  sequence_vars={list(s.sequence_variables)}  "
            f"n_tracks_anno={s.n_tracks_anno}  split_options={list(s.split_options) or 'none (add a split to train)'}"
            for s in self.species
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.describe()


def open_dataset(path: str | Path) -> RegRexDataset:
    """Open a RegRex dataset and describe its layout without loading sequence or target arrays.

    Args:
        path: A ``*.zarr`` store, or a directory containing exactly one.

    Returns:
        A :class:`RegRexDataset` handle with discovered species, target arrays, annotation
        availability, and schema version.

    Raises:
        UnsupportedDatasetError: The store does not use :data:`DATASET_SCHEMA_VERSION` or carries
            the development ``annotations/regions`` layout (see :func:`open_store`).
        ValueError: The store contains no species group or a species' core arrays violate the
            canonical shape, dtype, or alignment contract, or declared target metadata is invalid.
            A species without ``target`` is valid only when declared sequence-only.
        TypeError: The declared target metadata attr or an entry has the wrong type.
        MissingAnnotationError: A supervised species has no registered tracks annotation.
        InvalidAnnotationError: A sequence-only declaration contradicts the stored content (target
            arrays, target metadata or a tracks annotation), the tracks annotation's row count
            differs from the target's ``C``, a strand role is misplaced or repeated, or the sequence annotation declares
            an incomplete set of geometry variables.
    """
    store_path = resolve_store_path(path)
    root = open_store(store_path)
    inventory = read_inventory(root)

    species: list[SpeciesInfo] = []
    for name in sorted(root.group_keys()):
        grp = cast(zarr.Group, root[name])
        # A species group has at least one core-array name or the sequence-only declaration. Other
        # top-level groups lack all of them and are skipped; a partial core layout is an explicit error.
        if not any(core_name in grp for core_name in ("seq", "target", "id")) and SEQUENCE_ONLY_ATTR not in grp.attrs:
            continue
        sequence_only = is_sequence_only(grp, label=f"[{name}]")
        output_bins: int | None = None
        n_tracks_data: int | None = None
        if sequence_only:
            n_samples = validate_sequence_only_arrays(grp, label=f"[{name}]")
        else:
            n_samples, output_bins, n_tracks_data = validate_species_arrays(grp, label=f"[{name}]")
        input_length = model_input_length(cast(zarr.Array, grp["seq"]), label=f"[{name}]")

        label = f"{store_path} [{name}]"
        sequences_entry = inventory.entry_for(name, "sequences")
        sequence_variables = variable_names(root, sequences_entry) if sequences_entry is not None else ()
        sequence_roles = _variable_roles(root, sequences_entry)
        split_vars = tuple(variable for variable, role in sequence_roles.items() if role == ROLE_SPLIT)
        strand_variable(sequence_roles, get_axis("sequences"), label=f"{label} sequences annotation")
        tracks_entry = inventory.entry_for(name, "tracks")
        track_roles = _variable_roles(root, tracks_entry)
        n_tracks_anno = tracks_entry.n_rows if tracks_entry is not None else None
        if sequence_only:
            if tracks_entry is not None:
                msg = (
                    f"{label} is declared sequence-only but registers a tracks annotation ({tracks_entry.n_rows} "
                    "rows); a species without targets has no tracks. Remove the tracks annotation or the "
                    "sequence-only declaration."
                )
                logger.error(msg)
                raise InvalidAnnotationError(msg)
            # Partial geometry declarations stay invalid; without targets they mask nothing.
            declared_target_invalidity(sequence_variables, label=label)
            species.append(
                SpeciesInfo(
                    name=name,
                    n_samples=n_samples,
                    input_length=input_length,
                    output_bins=None,
                    n_tracks_data=None,
                    target_arrays=(),
                    sequence_variables=sequence_variables,
                    n_tracks_anno=None,
                    split_variables=split_vars,
                    has_target_invalidity=False,
                    sequence_only=True,
                )
            )
            continue
        if n_tracks_anno is None:
            msg = (
                f"{label} requires a registered tracks annotation with explicit track_id values, but has none; "
                "publish one with regrex.data.annotation_access.publish_frame(..., axis='tracks', ...) or "
                "rebuild the dataset."
            )
            logger.error(msg)
            raise MissingAnnotationError(msg)
        if n_tracks_anno != n_tracks_data:
            msg = (
                f"{label} tracks annotation registers {n_tracks_anno} tracks but 'target' has {n_tracks_data}; "
                "republish the tracks annotation for this store."
            )
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        strand = strand_variable(track_roles, get_axis("tracks"), label=f"{label} tracks annotation")
        species.append(
            SpeciesInfo(
                name=name,
                n_samples=n_samples,
                input_length=input_length,
                output_bins=output_bins,
                n_tracks_data=n_tracks_data,
                target_arrays=target_array_names(grp),
                sequence_variables=sequence_variables,
                n_tracks_anno=n_tracks_anno,
                split_variables=split_vars,
                target_metadata=read_target_metadata(grp, label=label),
                strand_variable=strand,
                has_target_invalidity=declared_target_invalidity(sequence_variables, label=label),
            )
        )

    if not species:
        found = sorted(root.group_keys())
        msg = f"No species groups (with 'seq'+'id' and 'target', or sequence-only) in Zarr store {store_path!r}; groups found: {found}"
        logger.error(msg)
        raise ValueError(msg)

    logger.info(
        "Opened RegRex dataset %s (schema_version=%d, species=%s, registered_annotations=%d)",
        store_path,
        DATASET_SCHEMA_VERSION,
        [s.name for s in species],
        len(inventory.entries),
    )
    return RegRexDataset(
        store_path=str(store_path),
        schema_version=DATASET_SCHEMA_VERSION,
        species=tuple(species),
        inventory=inventory,
    )
