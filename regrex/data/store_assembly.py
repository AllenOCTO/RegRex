"""Publication of one complete species group: core arrays, both annotations and target metadata.

Every builder that assembles a species from in-memory arrays and tables runs the same sequence of
core writes: :func:`~regrex.data.dataset_store.write_species_arrays`, then
:func:`~regrex.data.annotation_access.publish_frame` for the ``sequences`` and ``tracks``
annotations, then :func:`~regrex.data.target_storage.publish_target_metadata`. This module holds
that sequence once. Its callers own the store's lifecycle around it: the in-memory store keeps its
finalizer (:mod:`regrex.data.memory_store`) and persistent preparation stages into a temporary
directory and renames it (:mod:`regrex.data.table_preparation`). Streaming genomic builders write
arrays in batches and are not callers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.data.annotation_access import publish_frame
from regrex.data.annotations import VariableInfo
from regrex.data.dataset_store import DuplicateSequencePolicy, write_species_arrays
from regrex.data.target_storage import TargetMetadata, publish_target_metadata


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
) -> None:
    """Write a new species group's arrays, publish its annotations and declare its target metadata.

    Each step applies its own validation (see the core writers). A failure leaves whatever the
    failed step wrote; the caller removes or discards the store.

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
    """
    write_species_arrays(store_path, species, seq=seq, targets=targets, ids=ids)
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
