"""Tests for specificity scoring and its integration with SingleSpecieDataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import zarr

from regrex import Data
from regrex.data.loading.zarr_dataset import SingleSpecieDataset
from regrex.data.storage.annotations import InvalidAnnotationError
from regrex.data.targets.specificity import (
    _gini_1d,
    aggregate_target,
    apply_std_rule,
    compute_gini,
    compute_proportion,
)
from regrex.utils.sequence_encoding import NUM_BASES

# ---------------------------------------------------------------------------
# Score functions
# ---------------------------------------------------------------------------


def test_gini_zero_and_uniform():
    """Gini is 0 for a zero vector and 0 for a uniform vector."""
    assert _gini_1d(np.zeros(5)) == 0.0
    assert _gini_1d(np.ones(5)) == pytest.approx(0.0, abs=1e-6)


def test_gini_max_specificity():
    """A one-hot vector across n cell types has Gini = (n - 1) / n."""
    v = np.array([0.0, 0.0, 0.0, 1.0])
    assert _gini_1d(v) == pytest.approx(0.75, rel=1e-6)


def test_compute_gini_and_proportion_shapes():
    rng = np.random.default_rng(0)
    matrix = rng.random((20, 5)).astype(np.float32)
    g = compute_gini(matrix)
    p = compute_proportion(matrix)
    assert g.shape == (20,)
    assert p.shape == (20,)
    assert g.dtype == np.float64
    assert p.dtype == np.float64
    assert np.all((p >= 0.0) & (p <= 1.0))


def test_compute_gini_rejects_wrong_shape():
    with pytest.raises(ValueError, match="expects"):
        compute_gini(np.zeros(10))


def test_gini_offset_reduces_specificity_of_weak_peaks():
    scores = compute_gini(np.array([[1e-8, 0.0], [1.0, 0.0]]))
    np.testing.assert_allclose(scores, [1 / 42, 0.5], rtol=1e-6)


def test_compute_proportion_zero_rows():
    """Rows summing to zero must produce 0 (no NaN, no div-by-zero)."""
    matrix = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float32)
    p = compute_proportion(matrix)
    assert p[0] == 0.0
    assert p[1] == pytest.approx(3.0 / 6.0)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def test_aggregate_target_t1_is_squeeze():
    target = np.arange(12, dtype=np.float32).reshape(4, 1, 3)
    out = aggregate_target(target, aggregator="mean_all")
    np.testing.assert_array_equal(out, target[:, 0, :])


def test_aggregate_target_mean_all():
    target = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)  # (1, 2, 2)
    out = aggregate_target(target, aggregator="mean_all")
    np.testing.assert_allclose(out, np.array([[2.0, 3.0]]))


def test_aggregate_target_max():
    target = np.array([[[1.0, 5.0], [3.0, 2.0]]], dtype=np.float32)
    out = aggregate_target(target, aggregator="max")
    np.testing.assert_array_equal(out, np.array([[3.0, 5.0]]))


def test_aggregate_target_unknown_aggregator():
    target = np.zeros((1, 4, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="Unknown aggregator"):
        aggregate_target(target, aggregator="median")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Rule
# ---------------------------------------------------------------------------


def test_apply_std_rule_matches_manual():
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.95], dtype=np.float32)
    mask, stats = apply_std_rule(scores, std_threshold=1.0)
    manual_threshold = float(scores.mean() + 1.0 * scores.std())
    assert stats["threshold"] == pytest.approx(manual_threshold)
    np.testing.assert_array_equal(mask, scores > manual_threshold)
    assert stats["n_total"] == 5
    assert stats["n_specific"] == int(mask.sum())


# ---------------------------------------------------------------------------
# Fixtures for end-to-end IO + integration tests
# ---------------------------------------------------------------------------


@pytest.fixture
def specific_zarr(tmp_path):
    """Toy zarr with 40 sequences, T=1, F=4, deliberately mixed specificity."""
    zarr_root = tmp_path / "test.zarr"

    species = "Homo_sapiens"
    n, f = 40, 4

    rng = np.random.default_rng(0)

    # Half the sequences are broad (uniform across cell types); half are
    # cell-type-specific (one-hot with noise). Broad sequences -> low Gini,
    # specific sequences -> high Gini.
    broad = np.abs(rng.normal(loc=1.0, scale=0.05, size=(n // 2, f))).astype(np.float32)
    specific = np.zeros((n // 2, f), dtype=np.float32)
    for i in range(n // 2):
        specific[i, i % f] = 1.0 + rng.random() * 0.1
    target_2d = np.concatenate([broad, specific], axis=0)  # (N, F)
    target_3d = target_2d[:, None, :]  # (N, 1, F)

    seq = rng.integers(NUM_BASES, size=(n, 32), dtype=np.int8)
    starts = np.arange(n) * seq.shape[1]
    ids = [f"peak{i}" for i in range(n)]
    Data.from_arrays(
        seq=seq,
        targets=target_3d,
        tracks=pd.DataFrame({"track_id": [f"ct_{i}" for i in range(f)]}),
        sequences=pd.DataFrame({"id": ids, "chromosome": "chr1", "start": starts, "end": starts + seq.shape[1]}),
        species=species,
        target_metadata={"target": {"kind": "continuous"}},
    ).to_zarr(zarr_root)

    # Gini by pairwise absolute differences, independent of the production sorted-rank formula.
    shifted = target_2d.astype(np.float64) + 1e-7
    expected_gini = np.abs(shifted[:, :, None] - shifted[:, None, :]).sum(axis=(1, 2)) / (2 * f * shifted.sum(axis=1))
    return {
        "zarr_root": zarr_root,
        "species": species,
        "n_broad": n // 2,
        "n_specific": n // 2,
        "ids": ids,
        "expected_gini": expected_gini,
    }


# ---------------------------------------------------------------------------
# Compute + native-table integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [7, 8192], ids=["uneven-batches", "whole-population"])
def test_compute_specificity_end_to_end(specific_zarr, chunk_size):
    # Threshold 0.0 (mean itself) reliably separates the fixture's bimodal Gini
    # distribution (broad ~0.0, specific ~0.75); the standard 1-std threshold
    # would require a more heavy-tailed distribution to trigger.
    df, meta = Data(specific_zarr["zarr_root"]).compute_specificity(
        method="gini",
        rule="std",
        std_threshold=0.0,
        chunk_size=chunk_size,
        persist=True,
    )

    assert list(df.columns) == ["id", "specificity", "method", "is_specific"]
    assert df["id"].tolist() == specific_zarr["ids"]
    assert (df["method"] == "gini").all()
    scores = specific_zarr["expected_gini"]
    flags = np.arange(len(scores)) >= specific_zarr["n_broad"]
    np.testing.assert_allclose(df["specificity"], scores)
    np.testing.assert_array_equal(df["is_specific"], flags)
    saved = Data(specific_zarr["zarr_root"]).sequences
    assert saved["id"].tolist() == specific_zarr["ids"]
    np.testing.assert_allclose(saved["specificity_score"], scores)
    np.testing.assert_array_equal(saved["is_specific"], flags)

    # Metadata provenance is populated.
    assert meta["method"] == "gini"
    assert meta["rule"] == "std"
    assert meta["std_threshold"] == 0.0
    assert meta["score_threshold"] == pytest.approx(scores.mean())
    assert meta["chunk_size"] == chunk_size
    assert meta["n_total"] == len(df)


@pytest.mark.parametrize(
    ("name", "shape", "message"),
    [
        ("id", (39,), "disagree on N"),
        ("id", (41,), "disagree on N"),
        ("id", (40, 1), "'id' must have shape"),
        ("id", (), "'id' must have shape"),
        ("target", (40, 4), "'target' must have shape"),
        ("target", (40, 1, 4, 1), "'target' must have shape"),
        ("target", (), "'target' must have shape"),
    ],
    ids=["short-ids", "long-ids", "2d-ids", "scalar-id", "2d-target", "4d-target", "scalar-target"],
)
def test_data_rejects_malformed_population_before_scoring(specific_zarr, name, shape, message):
    path = specific_zarr["zarr_root"]
    group = zarr.open_group(str(path), mode="a")[specific_zarr["species"]]
    group.create_array(name, shape=shape, dtype=group[name].dtype, overwrite=True)
    with pytest.raises(InvalidAnnotationError, match=message):
        Data(path)


def test_compute_specificity_unknown_method_raises(specific_zarr):
    with pytest.raises(ValueError, match="Unknown method"):
        Data(specific_zarr["zarr_root"]).compute_specificity(
            method="entropy",  # type: ignore[arg-type]
            persist=False,
        )


def test_compute_specificity_invalid_chunk_size_raises(specific_zarr):
    with pytest.raises(ValueError, match="chunk_size"):
        Data(specific_zarr["zarr_root"]).compute_specificity(chunk_size=0, persist=False)


# ---------------------------------------------------------------------------
# Integration: SingleSpecieDataset with specificity_filter
# ---------------------------------------------------------------------------


@pytest.fixture
def scored_zarr(specific_zarr):
    Data(specific_zarr["zarr_root"]).compute_specificity(std_threshold=0.0, persist=True)
    return specific_zarr


def test_dataset_filter_reduces_indices_to_specific_only(scored_zarr):
    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": [],
        "test_chroms": [],
        "specificity_filter": {"enabled": True},
    }

    dataset = SingleSpecieDataset(
        zarr_root=scored_zarr["zarr_root"],
        split="train",
        species=scored_zarr["species"],
        split_config=split_config,
    )

    assert dataset.indices == list(range(scored_zarr["n_broad"], len(scored_zarr["ids"])))


def test_dataset_filter_disabled_is_noop(scored_zarr):
    n_total = len(scored_zarr["ids"])
    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": [],
        "test_chroms": [],
        "specificity_filter": {"enabled": False},
    }

    dataset = SingleSpecieDataset(
        zarr_root=scored_zarr["zarr_root"],
        split="train",
        species=scored_zarr["species"],
        split_config=split_config,
    )
    assert len(dataset) == n_total


def test_dataset_filter_respects_apply_to(scored_zarr):
    n_total = len(scored_zarr["ids"])

    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": [],
        "test_chroms": [],
        "specificity_filter": {"enabled": True, "apply_to": ["train"]},
    }

    train_ds = SingleSpecieDataset(
        zarr_root=scored_zarr["zarr_root"],
        split="train",
        species=scored_zarr["species"],
        split_config=split_config,
    )
    assert len(train_ds) == scored_zarr["n_specific"]

    # For val split, the base split is empty (val_chroms=[]) — but the filter
    # itself must not run because "val" is not in apply_to. Use train_chroms
    # semantics by moving all data to val for this check.
    split_config_val = {
        "method": "chromosome",
        "train_chroms": [],
        "val_chroms": ["chr1"],
        "test_chroms": [],
        "specificity_filter": {"enabled": True, "apply_to": ["train"]},
    }
    val_ds = SingleSpecieDataset(
        zarr_root=scored_zarr["zarr_root"],
        split="val",
        species=scored_zarr["species"],
        split_config=split_config_val,
    )
    assert len(val_ds) == n_total


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_filter_preserves_explicitly_empty_chromosome_split(scored_zarr, split):
    dataset = SingleSpecieDataset(
        zarr_root=scored_zarr["zarr_root"],
        species=scored_zarr["species"],
        split=split,
        split_config={
            "method": "chromosome",
            "train_chroms": [],
            "val_chroms": [],
            "test_chroms": [],
            "specificity_filter": {"enabled": True},
        },
    )
    assert len(dataset) == 0


def test_dataset_filter_missing_variable_raises(specific_zarr):
    # is_specific was never published on the sequence annotation.
    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": [],
        "test_chroms": [],
        "specificity_filter": {"enabled": True},
    }
    with pytest.raises(ValueError, match=r"compute_specificity\(persist=True\)"):
        SingleSpecieDataset(
            zarr_root=specific_zarr["zarr_root"],
            split="train",
            species=specific_zarr["species"],
            split_config=split_config,
        )
