"""Tests for the Borzoi-human Zarr repair script."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

_SCRIPT = Path(__file__).parents[2] / "scripts" / "repair_borzoi_human_zarr.py"
_spec = importlib.util.spec_from_file_location("repair_borzoi_human_zarr", _SCRIPT)
repair = importlib.util.module_from_spec(_spec)
sys.modules["repair_borzoi_human_zarr"] = repair
_spec.loader.exec_module(repair)


def test_repair_coords_writes_target_invalidity_columns(tmp_path):
    """The repaired parquet must satisfy the explicit target-mask schema."""
    parquet_path = tmp_path / "human_coords.parquet"
    pd.DataFrame(
        {
            "chrom": ["chr1", "chr2"],
            "start": [0, 100],
            "end": [196_608, 196_708],
            "left_pad": [0, 0],
            "right_pad": [0, 0],
        }
    ).to_parquet(parquet_path, index=False)
    padding_table = pd.DataFrame(
        {
            "chrom": ["chr1", "chr2"],
            "tgt_start": [0, 100],
            "tgt_end": [196_608, 196_708],
            "left_pad": [153_840, 0],
            "right_pad": [0, 163_841],
        }
    )

    n_updated, n_total = repair.repair_coords_parquet(str(parquet_path), padding_table, apply=True)

    coords = pd.read_parquet(parquet_path)
    assert (n_updated, n_total) == (2, 2)
    assert coords["tgt_n_left_invalid"].tolist() == [0, 0]
    assert coords["tgt_n_right_invalid"].tolist() == [0, 1]

    n_updated_again, _ = repair.repair_coords_parquet(str(parquet_path), padding_table, apply=True)
    assert n_updated_again == 0
