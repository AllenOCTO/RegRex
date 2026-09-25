"""Self-describing RegRex dataset format and one-call loader.

Current datasets are one Zarr store at schema version :data:`DATASET_SCHEMA_VERSION` (see
:mod:`regrex.data.dataset_store`). Each species group contains aligned ``seq``, ``target`` and
``id`` arrays plus, optionally, registered ``sequences`` and ``tracks`` annotations (see
:mod:`regrex.data.annotations`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import zarr

from regrex.data.annotations import ROLE_ATTR, ROLE_SPLIT, get_axis
from regrex.data.dataset_store import (
    ANNOTATIONS_GROUP,
    DATASET_SCHEMA_VERSION,
    PRE_RELEASE_AXIS,
    PRE_RELEASE_MESSAGE,
    AnnotationEntry,
    AnnotationInventory,
    AnnotationStatus,
    UnsupportedDatasetError,
    check_entry,
    open_store,
    read_inventory,
    require_present,
    variable_names,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import path_exists, rglob, rjoin

logger = setup_logger(__name__)


def _split_variable_names(root: zarr.Group, entry: AnnotationEntry | None) -> tuple[str, ...]:
    """Names of the registered sequence variables with role ``split``, from array attrs only.

    Reads each variable array's attrs directly off the Zarr group metadata -- the same cheap,
    metadata-only survey :func:`~regrex.data.dataset_store.variable_names` does -- rather than
    loading and validating the annotation's values.
    """
    if entry is None:
        return ()
    group = require_present(root, entry)
    dim = get_axis(entry.axis).dim
    names = (name for name in group.array_keys() if name != dim)
    return tuple(sorted(name for name in names if group[name].attrs.get(ROLE_ATTR) == ROLE_SPLIT))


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
    # Otherwise a store root is recognised by its v3 ``zarr.json`` (or v2 ``.zgroup``).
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


@dataclass(frozen=True)
class SpeciesInfo:
    """Discovered metadata for one species group.

    Attributes:
        name: Species group name.
        n_samples: Number of windows ``N`` (``target`` axis 0).
        output_bins: Target bins per window (``target`` axis 1).
        n_celltypes: Output tracks ``C`` (``target`` axis 2).
        target_arrays: Names of target arrays present (``target`` plus any ``target__*``).
        sequence_variables: Variable names on the registered sequence annotation, or ``()`` when
            none is registered.
        n_tracks: Row count of the registered tracks annotation, or ``None`` when none is
            registered.
        split_variables: Names of the sequence variables with role ``split`` -- the values
            ``split_config: {method: annotation, column: ...}`` can select -- or ``()`` when no
            sequence annotation is registered.
    """

    name: str
    n_samples: int
    output_bins: int
    n_celltypes: int
    target_arrays: tuple[str, ...]
    sequence_variables: tuple[str, ...] = ()
    n_tracks: int | None = None
    split_variables: tuple[str, ...] = ()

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
            f"    {s.name}  N={s.n_samples}  bins={s.output_bins}  C={s.n_celltypes}  "
            f"targets={list(s.target_arrays)}  sequence_vars={list(s.sequence_variables)}  "
            f"n_tracks={s.n_tracks}  split_options={list(s.split_options) or 'none (add a split to train)'}"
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
        UnsupportedDatasetError: The store does not use :data:`DATASET_SCHEMA_VERSION`, or a
            species group carries a stray ``annotations/regions`` group from the pre-release
            development layout.
        ValueError: The store contains no species group (no ``seq``+``target`` group), or a
            ``target`` array is not the canonical rank-3 ``(N, output_bins, C)``.
    """
    store_path = resolve_store_path(path)
    root = open_store(store_path)
    inventory = read_inventory(root)

    species: list[SpeciesInfo] = []
    for name in sorted(root.group_keys()):
        grp = cast(zarr.Group, root[name])
        # A species group holds both sequence and target arrays. Other top-level groups
        # lack these and are skipped.
        if "seq" not in grp or "target" not in grp:
            continue
        # A stray, unregistered 'annotations/regions' group means this species was written
        # (or partially rebuilt) under the pre-release development layout; metadata-only check.
        annotations_grp = grp.get(ANNOTATIONS_GROUP)
        if isinstance(annotations_grp, zarr.Group) and PRE_RELEASE_AXIS in annotations_grp:
            msg = PRE_RELEASE_MESSAGE.format(species=name)
            logger.error(msg)
            raise UnsupportedDatasetError(msg)
        tgt_shape = tuple(int(x) for x in cast(zarr.Array, grp["target"]).shape)
        if len(tgt_shape) != 3:
            msg = f"[{name}] 'target' must be rank-3 (N, output_bins, C); got shape {tgt_shape}"
            logger.error(msg)
            raise ValueError(msg)
        n_samples, output_bins, n_celltypes = tgt_shape

        sequences_entry = inventory.entry_for(name, "sequences")
        sequence_variables = variable_names(root, sequences_entry) if sequences_entry is not None else ()
        split_vars = _split_variable_names(root, sequences_entry)
        tracks_entry = inventory.entry_for(name, "tracks")
        if tracks_entry is not None:
            require_present(root, tracks_entry)
        n_tracks = tracks_entry.n_rows if tracks_entry is not None else None

        target_arrays = tuple(k for k in sorted(grp.array_keys()) if k == "target" or k.startswith("target__"))
        species.append(
            SpeciesInfo(
                name=name,
                n_samples=n_samples,
                output_bins=output_bins,
                n_celltypes=n_celltypes,
                target_arrays=target_arrays,
                sequence_variables=sequence_variables,
                n_tracks=n_tracks,
                split_variables=split_vars,
            )
        )

    if not species:
        found = sorted(root.group_keys())
        msg = f"No species groups (with 'seq'+'target') in Zarr store {store_path!r}; groups found: {found}"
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
