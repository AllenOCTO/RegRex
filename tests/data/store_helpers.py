"""Synthetic dataset stores for tests."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from regrex.data.dataset_store import publish_frame, stamp_schema_version
from regrex.utils.sequence_encoding import NUM_BASES


def publish_annotations(
    store: str | Path,
    species: str,
    regions: pd.DataFrame,
    track_ids: Sequence[str] | None = None,
) -> None:
    """Publish a regions annotation and (optionally) a tracks annotation for an existing species group."""
    publish_frame(store, species, "regions", regions, produced_by="tests")
    if track_ids is not None:
        publish_frame(store, species, "tracks", pd.DataFrame({"track_id": list(track_ids)}), produced_by="tests")


def make_store(
    store: str | Path,
    species: str = "human",
    n_regions: int = 4,
    input_length: int = 8,
    output_bins: int = 2,
    track_ids: Sequence[str] = ("t0", "t1"),
    regions: pd.DataFrame | None = None,
    seed: int = 0,
) -> str:
    """Create a schema-stamped store with ``seq``, ``target``, ``id`` and both annotations.

    ``regions`` defaults to one window per chromosome ``chr1``..; its ``id`` column (if given)
    becomes ``<species>/id``.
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
    publish_annotations(store, species, regions, track_ids)
    return str(store)
