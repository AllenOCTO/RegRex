"""Synthetic dataset stores for tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from regrex.data.annotation_access import publish_frame
from regrex.data.annotations import SEQUENCES, VariableInfo, split_info
from regrex.data.dataset_store import stamp_schema_version, write_species_arrays
from regrex.utils.sequence_encoding import NUM_BASES

_SPLIT_LIKE_PREFIX = "fold_"
"""Column-name prefix (besides the literal ``"split"``) auto-tagged with role ``split``."""


def _auto_variable_info(name: str) -> str | VariableInfo:
    """Default metadata for a sequences column not given an explicit description.

    Split-like columns (named ``split`` or ``fold_*``) get role ``split`` so tests can select
    them with ``split_config: {method: annotation}`` without spelling out :func:`split_info`
    every time; everything else gets a generic test description.
    """
    description = f"Test variable {name}."
    if name == "split" or name.startswith(_SPLIT_LIKE_PREFIX):
        return split_info(description)
    return description


def publish_annotations(
    store: str | Path,
    species: str,
    sequences: pd.DataFrame,
    track_ids: Sequence[str] | None = None,
    *,
    variables: Mapping[str, str | VariableInfo] | None = None,
) -> None:
    """Publish a sequence annotation and (optionally) a tracks annotation for an existing species group.

    Args:
        variables: Per-column description/:class:`VariableInfo` overrides for the sequences frame.
            Columns not named here (other than the ID and coordinate columns) get an
            auto-generated description; see :func:`_auto_variable_info`.
    """
    skip = {SEQUENCES.id_name, *SEQUENCES.coordinates}
    resolved_variables = {
        name: (variables or {}).get(name, _auto_variable_info(name)) for name in sequences.columns if name not in skip
    }
    publish_frame(
        store,
        species,
        "sequences",
        sequences,
        description="Test sequence annotation.",
        variables=resolved_variables,
        produced_by="tests",
    )
    if track_ids is not None:
        publish_frame(
            store,
            species,
            "tracks",
            pd.DataFrame({"track_id": list(track_ids)}),
            description="Test tracks annotation.",
            produced_by="tests",
        )


def make_store(
    store: str | Path,
    species: str = "human",
    n_sequences: int = 4,
    input_length: int = 8,
    output_bins: int = 2,
    track_ids: Sequence[str] = ("t0", "t1"),
    sequences: pd.DataFrame | None = None,
    seed: int = 0,
    annotations: bool = True,
    variables: Mapping[str, str | VariableInfo] | None = None,
) -> str:
    """Create a schema-stamped store with ``seq``, ``target``, ``id`` and, by default, both annotations.

    ``sequences`` defaults to one window per chromosome ``chr1``..; its ``id`` column (if given)
    becomes ``<species>/id``.

    Args:
        annotations: Publish the sequence and tracks annotations. ``False`` leaves the species
            group with only ``seq``/``target``/``id``, for testing datasets without annotations.
        variables: Forwarded to :func:`publish_annotations` (per-column description overrides).
    """
    rng = np.random.default_rng(seed)
    root = zarr.open_group(str(store), mode="a")
    stamp_schema_version(root)
    if sequences is None:
        sequences = pd.DataFrame(
            {
                "id": [f"{species}_{i}" for i in range(n_sequences)],
                "chromosome": [f"chr{i + 1}" for i in range(n_sequences)],
                "start": np.arange(n_sequences, dtype=np.int64) * 1000,
                "end": np.arange(n_sequences, dtype=np.int64) * 1000 + input_length,
            }
        )
    n = len(sequences)
    group = root.require_group(species)
    group.create_array("seq", data=rng.integers(0, NUM_BASES, size=(n, input_length), dtype=np.int8), overwrite=True)
    group.create_array("target", data=rng.random((n, output_bins, len(track_ids)), dtype=np.float32), overwrite=True)
    ids = group.create_array("id", shape=(n,), dtype=str, overwrite=True)
    ids[:] = np.asarray(sequences["id"], dtype=object)
    if annotations:
        publish_annotations(store, species, sequences, track_ids, variables=variables)
    return str(store)


def make_sequence_only_store(
    store: str | Path,
    species: str = "human",
    *,
    seq: np.ndarray | None = None,
    sequences: pd.DataFrame | None = None,
    variables: Mapping[str, str | VariableInfo] | None = None,
    seed: int = 0,
) -> str:
    """Create a species group declared sequence-only: ``seq``, ``id``, the marker and a sequences annotation.

    ``seq`` defaults to random canonical bases ``(len(sequences), 8)``; ``sequences`` defaults to
    coordinate-free rows ``<species>_<i>``. No target, tracks annotation or target metadata is written.
    """
    if sequences is None:
        n_rows = 4 if seq is None else len(seq)
        sequences = pd.DataFrame({"id": [f"{species}_{i}" for i in range(n_rows)]})
    if seq is None:
        seq = np.random.default_rng(seed).integers(0, NUM_BASES, size=(len(sequences), 8), dtype=np.int8)
    write_species_arrays(store, species, seq=seq, targets=None, ids=list(sequences["id"]))
    publish_annotations(store, species, sequences, variables=variables)
    return str(store)
