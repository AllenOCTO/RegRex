"""Publication of one complete species group: core arrays, both annotations and target metadata.

Every builder that assembles a species from in-memory arrays and tables runs the same sequence of
core writes: :func:`~regrex.data.storage.store_arrays.write_species_arrays`, then
:func:`~regrex.data.storage.annotation_access.publish_frame` for the ``sequences`` and ``tracks``
annotations, then :func:`~regrex.data.storage.target_storage.publish_target_metadata`. This module holds
that sequence once. :func:`publish_new_store` adds the lifecycle of a new on-disk store: a
:class:`SpeciesPublication` is written into a hidden sibling directory that is renamed into place
only after every write succeeds, so a failed run leaves nothing at the destination. Table export
(:mod:`regrex.data.preparation.table_export`) and ``Data.to_zarr`` publish through it; the in-memory store
keeps its own finalizer (:mod:`regrex.data.storage.memory_store`). Streaming genomic builders write arrays
in batches and are not callers.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn
from uuid import uuid4

import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.data.storage.annotation_access import publish_frame
from regrex.data.storage.annotations import VariableInfo
from regrex.data.storage.sequence_integrity import DuplicateSequencePolicy
from regrex.data.storage.store_arrays import write_species_arrays
from regrex.data.storage.target_storage import TargetMetadata, publish_target_metadata
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


@dataclass(frozen=True)
class AnnotationTable:
    """One annotation to publish: its frame with the axis ID column, description, variables and provenance."""

    frame: pd.DataFrame
    description: str
    variables: Mapping[str, str | VariableInfo] | None = None
    provenance: Mapping[str, Any] | None = None


def write_species_dataset(
    store_path: str | Path,
    species: str,
    *,
    seq: npt.NDArray[np.generic],
    targets: Mapping[str, npt.NDArray[np.generic]],
    ids: Sequence[str],
    sequences: AnnotationTable,
    tracks: AnnotationTable,
    target_metadata: Mapping[str, TargetMetadata],
    produced_by: str,
    duplicate_sequence_policy: DuplicateSequencePolicy,
    array_attrs: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """Write a new species group's arrays, publish its annotations and declare its target metadata.

    Each step applies its own validation (see the core writers), whatever produced the payload. A
    failure leaves whatever the failed step wrote; the caller removes or discards the store.

    Args:
        store_path: Dataset store; created when absent.
        species: New species group name.
        seq: Canonical integer DNA ``(N, L)``.
        targets: ``target`` (required) and derived ``target__<name>`` arrays, ``(N, output_bins, C)``.
        ids: The ``N`` sequence IDs in row order.
        sequences: The sequences annotation, aligned to the ``N`` rows by its ``id`` column.
        tracks: The tracks annotation, ``C`` rows with ``track_id``.
        target_metadata: Declared kind (and class order) per target array.
        produced_by: Component recorded as the annotations' producer.
        duplicate_sequence_policy: Persisted duplicate handling for the sequences annotation.
        array_attrs: Attrs per core array name, for example ``{"seq": {"shift_pad": 2}}``; see
            :func:`~regrex.data.storage.store_arrays.write_species_arrays`.
    """
    write_species_arrays(store_path, species, seq=seq, targets=targets, ids=ids, array_attrs=array_attrs)
    publish_frame(
        store_path,
        species,
        "sequences",
        sequences.frame,
        description=sequences.description,
        variables=sequences.variables,
        produced_by=produced_by,
        provenance=sequences.provenance,
        duplicate_sequence_policy=duplicate_sequence_policy,
    )
    publish_frame(
        store_path,
        species,
        "tracks",
        tracks.frame,
        description=tracks.description,
        variables=tracks.variables,
        produced_by=produced_by,
        provenance=tracks.provenance,
    )
    publish_target_metadata(store_path, species, target_metadata)


@dataclass(frozen=True)
class SpeciesPublication:
    """One complete species group ready to publish: the arguments of :func:`write_species_dataset`.

    Attributes:
        species: New species group name.
        seq: Canonical integer DNA ``(N, L)``.
        targets: ``target`` (required) and derived ``target__<name>`` arrays, ``(N, output_bins, C)``.
        ids: The ``N`` sequence IDs in row order.
        sequences: The sequences annotation, aligned to the ``N`` rows by its ``id`` column.
        tracks: The tracks annotation, ``C`` rows with ``track_id``.
        target_metadata: Declared kind (and class order) per target array.
        produced_by: Component recorded as the annotations' producer.
        duplicate_sequence_policy: Persisted duplicate handling for the sequences annotation.
        array_attrs: Attrs per core array name that are part of the stored geometry contract, such
            as the ``seq`` ``shift_pad`` flank; empty for arrays without one.
    """

    species: str
    seq: npt.NDArray[np.generic]
    targets: Mapping[str, npt.NDArray[np.generic]]
    ids: Sequence[str]
    sequences: AnnotationTable
    tracks: AnnotationTable
    target_metadata: Mapping[str, TargetMetadata]
    produced_by: str
    duplicate_sequence_policy: DuplicateSequencePolicy
    array_attrs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def require_new_store_path(output_path: str | Path) -> Path:
    """Return ``output_path`` as a local path that does not exist yet.

    Raises:
        ValueError: The path is a URL.
        FileExistsError: Something already exists at the path (a store, directory, file or symlink).
    """
    if "://" in str(output_path):
        _fail(ValueError, f"output_path must be a local filesystem path; got {str(output_path)!r}.")
    path = Path(output_path)
    if path.exists() or path.is_symlink():
        _fail(
            FileExistsError,
            f"{path} already exists; refusing to overwrite it. Choose a new output path, or remove the "
            "existing store yourself first.",
        )
    return path


def publish_new_store(output_path: str | Path, publication: SpeciesPublication, *, label: str) -> Path:
    """Write ``publication`` as a new single-species store at ``output_path``, all or nothing.

    The store is written into a hidden sibling directory (``.<name>.partial-<random>``) and renamed
    to ``output_path`` only after every write succeeds; a failure removes the partial directory and
    leaves nothing at ``output_path``. The parent directory is created when absent. This follows the
    store's one-writer contract: the destination is checked before writing and the rename is not a
    lock, so two concurrent exports to the same path are not protected against each other.

    Args:
        output_path: New local store path; must not exist.
        publication: The species group to write.
        label: Names the operation in log messages.

    Returns:
        ``output_path`` as a :class:`~pathlib.Path`.

    Raises:
        FileExistsError: ``output_path`` exists.
        ValueError: ``output_path`` is a URL, or the publication fails validation (see
            :func:`write_species_dataset`).
    """
    with new_store_destination(output_path, label=label) as staging:
        write_species_dataset(
            staging,
            publication.species,
            seq=publication.seq,
            targets=publication.targets,
            ids=publication.ids,
            sequences=publication.sequences,
            tracks=publication.tracks,
            target_metadata=publication.target_metadata,
            produced_by=publication.produced_by,
            duplicate_sequence_policy=publication.duplicate_sequence_policy,
            array_attrs=publication.array_attrs,
        )
    return Path(output_path)


@contextmanager
def new_store_destination(output_path: str | Path, *, label: str) -> Iterator[Path]:
    """Stage a new local store and publish it on success; requires an exclusive writer."""
    path = require_new_store_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.partial-{uuid4().hex}")
    try:
        yield staging
        require_new_store_path(path)
        os.rename(staging, path)
    except BaseException:
        logger.error("%s: publication failed; removing the partial store %s.", label, staging)
        if staging.exists():
            shutil.rmtree(staging)
        raise
