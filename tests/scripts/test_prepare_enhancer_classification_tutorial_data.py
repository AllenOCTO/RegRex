"""Tests for the locus grouping of ``scripts/prepare_enhancer_classification_tutorial_data.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "prepare_enhancer_classification_tutorial_data.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_enhancer_classification_tutorial_data", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _table(**columns: list[str]) -> pd.DataFrame:
    rows = len(next(iter(columns.values())))
    blank = {column: ["NA"] * rows for column in ("Coordinates", "mm10 coordinates", "hg38 coordinates")}
    return pd.DataFrame({**blank, **columns})


def test_interval_nested_in_a_long_one_joins_its_group():
    """C lies inside A but not B; comparing only sorted neighbours would leave C alone."""
    groups = _load().overlap_groups(
        _table(**{"mm10 coordinates": ["chr1:0-1000", "chr1:100-200", "chr1:500-600", "chr1:2000-2100"]})
    )
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_groups_join_across_columns_and_respect_chromosomes():
    """A mouse row and a human row are linked through their shared hg38 ortholog interval."""
    groups = _load().overlap_groups(
        _table(
            **{
                "Coordinates": ["chr1:0-500", "chr5:0-500", "chr2:0-500"],
                "mm10 coordinates": ["chr1:0-500", "NA", "chr2:0-500"],
                "hg38 coordinates": ["chr8:100-600", "chr8:400-900", "chr9:100-600"],
            }
        )
    )
    assert groups[0] == groups[1]
    assert groups[2] != groups[0]


def test_store_keeps_one_validated_row_per_sequence_in_class_order(tmp_path):
    """Only labelled rows with a class enter the store, deduplicated by sequence, with one-hot targets."""
    module = _load()
    table = pd.DataFrame(
        {
            "enhancer_id": ["e0", "e1", "e2", "e3", "e4"],
            "genome": ["mm10"] * 5,
            "primary_tcp": ["Astro", "Sst", "Sst", "L5_ET", "Neuron"],
            "labeling": ["On_Target_strong", "On_Target_weak", "On_Target_weak", "No_Labeling_none", "On_Target_weak"],
            "cell_class": ["Non-neuronal", "GABAergic", "GABAergic", "Glutamatergic", None],
            "split": ["train", "val", "val", "test", "train"],
            "sequence": ["ACGT" * 100, "GGCC" * 100, "GGCC" * 100, "TTAA" * 100, "CCAA" * 100],
        }
    )
    data = module.write_store(table, tmp_path / "store.zarr").split("split")
    assert data.sequences["id"].tolist() == ["e0", "e1"]  # e2 duplicates e1, e3 unlabelled, e4 classless
    assert data.tracks["track_id"].tolist() == list(module.CLASSES)
    assert data.input_length == module.INPUT_LENGTH
    target = data.target()
    assert target.shape == (2, 1, len(module.CLASSES))
    assert target[:, 0].argmax(axis=1).tolist() == [
        module.CLASSES.index("Non-neuronal"),
        module.CLASSES.index("GABAergic"),
    ]
    assert data.seq(as_str=True)[0].strip(".") == "ACGT" * 100  # centred in padding ("." in strings)
