"""Synthetic dataset stores for tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from regrex.data.annotations import REGIONS, VariableInfo, split_info
from regrex.data.dataset_store import publish_frame, stamp_schema_version
from regrex.utils.sequence_encoding import NUM_BASES

_SPLIT_LIKE_PREFIX = "fold_"
"""Column-name prefix (besides the literal ``"split"``) auto-tagged with role ``split``."""


def _auto_variable_info(name: str) -> str | VariableInfo:
    """Default metadata for a regions column not given an explicit description.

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
    regions: pd.DataFrame,
    track_ids: Sequence[str] | None = None,
    *,
    variables: Mapping[str, str | VariableInfo] | None = None,
) -> None:
    """Publish a regions annotation and (optionally) a tracks annotation for an existing species group.

    Args:
        variables: Per-column description/:class:`VariableInfo` overrides for the regions frame.
            Columns not named here (other than the ID and coordinate columns) get an
            auto-generated description; see :func:`_auto_variable_info`.
    """
    skip = {REGIONS.id_name, *REGIONS.coordinates}
    resolved_variables = {
        name: (variables or {}).get(name, _auto_variable_info(name)) for name in regions.columns if name not in skip
    }
    publish_frame(
        store,
        species,
        "regions",
        regions,
        description="Test regions annotation.",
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
    n_regions: int = 4,
    input_length: int = 8,
    output_bins: int = 2,
    track_ids: Sequence[str] = ("t0", "t1"),
    regions: pd.DataFrame | None = None,
    seed: int = 0,
    annotations: bool = True,
    variables: Mapping[str, str | VariableInfo] | None = None,
) -> str:
    """Create a schema-stamped store with ``seq``, ``target``, ``id`` and, by default, both annotations.

    ``regions`` defaults to one window per chromosome ``chr1``..; its ``id`` column (if given)
    becomes ``<species>/id``.

    Args:
        annotations: Publish the regions and tracks annotations. ``False`` leaves the species
            group with only ``seq``/``target``/``id``, for testing datasets without annotations.
        variables: Forwarded to :func:`publish_annotations` (per-column description overrides).
    """
    rng = np.random.default_rng(seed)
    root = zarr.open_group(str(store), mode="a")
    stamp_schema_version(root)
    if regions is None:
        regions = pd.DataFrame(
            {
                "id": [f"{species}_{i}" for i in range(n_regions)],
                "chromosome": [f"chr{i + 1}" for i in range(n_regions)],
                "start": np.arange(n_regions, dtype=np.int64) * 1000,
                "end": np.arange(n_regions, dtype=np.int64) * 1000 + input_length,
            }
        )
    n = len(regions)
    group = root.require_group(species)
    group.create_array("seq", data=rng.integers(0, NUM_BASES, size=(n, input_length), dtype=np.int8), overwrite=True)
    group.create_array("target", data=rng.random((n, output_bins, len(track_ids)), dtype=np.float32), overwrite=True)
    ids = group.create_array("id", shape=(n,), dtype=str, overwrite=True)
    ids[:] = np.asarray(regions["id"], dtype=object)
    if annotations:
        publish_annotations(store, species, regions, track_ids, variables=variables)
    return str(store)
