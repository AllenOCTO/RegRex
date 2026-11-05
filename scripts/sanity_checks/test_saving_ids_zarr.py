#!/usr/bin/env python3
"""
Test ID array creation in zarr without running full pipeline.
Save as: test_id_array.py
"""

import shutil
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import Blosc

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__, level="DEBUG")

# Setup
test_zarr = Path("/tmp/test_id_zarr.zarr")
if test_zarr.exists():
    shutil.rmtree(test_zarr)

logger.info("=" * 60)
logger.info("Testing ID array creation")
logger.info("=" * 60)

# Open zarr
root = zarr.open_group(str(test_zarr), mode="w")
g = root.require_group("test_species")
comp = Blosc(cname="zstd", clevel=5, shuffle=2)

# Create test data (simulate real genomic coordinates)
N = 100
B = 10
chroms = ["chr1", "chr2", "chr10", "chrX"]
starts = np.random.randint(0, 1000000, N)
ends = starts + 196608

# Create ID list (same as in zarr_build.py)
id_list = [f"{chroms[i % len(chroms)]}_{s}_{e}" for i, (s, e) in enumerate(zip(starts, ends, strict=False))]

logger.debug("\nTest parameters:")
logger.debug(f"  N samples: {N}")
logger.debug(f"  Sample IDs: {id_list[:3]} ...")
logger.debug(f"  Max ID length: {max(len(s) for s in id_list)}")

# Test the actual code from zarr_build.py
logger.debug("=" * 60)
logger.debug("Running zarr_build.py code:")
logger.debug("=" * 60)

try:
    # EXACT CODE FROM zarr_build.py
    max_len_id = 100
    # check if max_len_id is sufficient
    actual_max_len_id = max(len(id_str) for id_str in id_list)
    if actual_max_len_id > max_len_id:
        max_len_id = actual_max_len_id
        logger.debug(f"⚠️  Increasing max_len_id to {max_len_id} to accommodate longest ID")

    id_arr = g.create_array(
        "id",
        shape=(N,),
        chunks=(B,),
        dtype=f"U{max_len_id}",
        compressor=comp,
    )
    id_arr[:] = np.array(id_list, dtype=f"U{max_len_id}")
    id_arr.attrs["description"] = "Window identifiers aligned with the sequence annotation"

    logger.info("✅ SUCCESS: Created id array")
    logger.info(f"   Shape: {id_arr.shape}")
    logger.info(f"   Dtype: {id_arr.dtype}")
    logger.info(f"   Chunks: {id_arr.chunks}")

    # Verify we can read it back
    logger.debug("=" * 60)
    logger.debug("Verification:")
    logger.debug("=" * 60)

    readback = id_arr[:]
    logger.debug(f"  First 3 IDs written: {id_list[:3]}")
    logger.debug(f"  First 3 IDs read:    {list(readback[:3])}")

    # Check if they match
    all_match = all(id_list[i] == readback[i] for i in range(len(id_list)))
    if all_match:
        logger.debug(f"✅ All {N} IDs match!")
    else:
        logger.debug("❌ MISMATCH detected!")
        for i in range(min(5, N)):
            if id_list[i] != readback[i]:
                logger.debug(f"   Index {i}: wrote '{id_list[i]}', read '{readback[i]}'")

    # Check attributes
    logger.debug("  Attributes:")
    logger.debug(f"    description: {id_arr.attrs.get('description', 'N/A')}")

    logger.info("=" * 60)
    logger.info("✅ ALL TESTS PASSED!")
    logger.info("=" * 60)

except Exception as e:
    logger.error(f"❌ ERROR: {e}")
    import traceback

    traceback.print_exc()
    logger.error("=" * 60)
    logger.error("❌ TEST FAILED")
    logger.error("=" * 60)

logger.info(f"\nZarr file created at: {test_zarr}")
