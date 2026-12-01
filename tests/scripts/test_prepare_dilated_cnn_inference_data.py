"""Tests for the region table built by ``scripts/prepare_dilated_cnn_inference_data.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import anndata as ad
import numpy as np
import pandas as pd
import pyfaidx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "prepare_dilated_cnn_inference_data.py"


@pytest.fixture
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_dilated_cnn_inference_data", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_table_holds_only_test_regions_with_their_sequence_and_values(script: ModuleType, tmp_path: Path) -> None:
    length = script.REGION_LENGTH
    rng = np.random.default_rng(0)
    chrom = "".join(rng.choice(list("acgt"), size=12 * length))
    (tmp_path / "genome.fa").write_text(f">chrT\n{chrom}\n")
    starts = np.arange(12) * length
    splits = ["train", "test", "val", "test"] * 3
    var = pd.DataFrame(
        {"chr": "chrT", "start": starts, "end": starts + length, "split": splits},
        index=[f"chrT:{s}-{s + length}" for s in starts],
    )
    values = np.arange(3 * 12, dtype=np.float32).reshape(3, 12)  # (cell types, regions)
    atlas = ad.AnnData(X=values, obs=pd.DataFrame(index=["B", "A", "C"]), var=var)

    table = script.prepare_regions(atlas, pyfaidx.Fasta(str(tmp_path / "genome.fa")), num_regions=4, seed=1)

    assert table.columns.tolist() == ["chrom", "start", "end", "sequence", "B", "A", "C"]
    assert set(var.loc[table.index, "split"]) == {"test"}
    assert table["start"].is_monotonic_increasing
    for name, row in table.iterrows():
        assert row["sequence"] == chrom[row["start"] : row["end"]].upper()
        column = var.index.get_loc(name)
        np.testing.assert_array_equal(row[["B", "A", "C"]].to_numpy(dtype=np.float32), values[:, column])
