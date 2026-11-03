from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
import zarr
from numpy.typing import NDArray

from regrex.data.storage.annotation_storage import resolve
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

zarr_base_path = "/scratch1/basal_ganglia/dataset.zarr"

# Open zarr as a group (avoids Array|Group union)
root: zarr.Group = zarr.open_group(zarr_base_path, mode="r")

# List species
logger.info("Species: %s", list(root.group_keys()))

# Check one species
human_node = root["Homo_sapiens"]
human: zarr.Group = cast(zarr.Group, human_node)  # explicit narrow

logger.info("Human arrays: %s", list(human.array_keys()))

seq_arr = cast(zarr.Array, human["seq"])
target_arr = cast(zarr.Array, human["target"])
mask_arr = cast(zarr.Array, human["mask"])

logger.info("  seq: %s, %s", seq_arr.shape, seq_arr.dtype)
logger.info("  target: %s", target_arr.shape)
logger.info("  mask: %s", mask_arr.shape)

if "similarity" in human:
    sim_arr = cast(zarr.Array, human["similarity"])
    logger.info("  similarity: %s", sim_arr.shape)
    logger.info("  targets: %s", human["similarity"].attrs.get("target_species"))

# Load the sequence annotation
coords: pd.DataFrame = resolve(zarr_base_path, "Homo_sapiens", "sequences").read()
logger.info("\nSequences sample:\n%s", coords.head(3))

# Check one sequence
i = 2
logger.info("First sequence:")

# Safer than chained indexing for typing; help mypy with a cast
row = coords.iloc[i]
seq_id = cast(str, row["id"])
logger.info("  ID: %s", seq_id)

# Slice the sequence; help mypy with ndarray typing and int()
seq_prefix: NDArray[np.integer] = cast(NDArray[np.integer], seq_arr[i, :1500])  # type: ignore[type-arg]
alphabet = "ACGTN"
seq_str = "".join(alphabet[int(x)] for x in seq_prefix.tolist())
logger.info("  seq: %s", seq_str)

# Sum a single target row; cast to ndarray for .sum()
target_row = cast(NDArray[np.number], target_arr[i])  # type: ignore[type-arg]
logger.info("  target sum: %s", target_row.sum())

if "similarity" in human:
    sim_row = cast(NDArray[np.floating], sim_arr[i])  # type: ignore[type-arg]
    logger.info("  similarity: %s & %s", sim_row[0], sim_row[1])
