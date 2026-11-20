"""Tests for specificity scoring and its integration with SingleSpecieDataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.loading.zarr_dataset import SingleSpecieDataset
from regrex.data.storage.annotation_access import publish_frame, set_annotation_variables
from regrex.data.storage.annotations import AnnotationVariable
from regrex.data.storage.dataset_store import stamp_schema_version
from regrex.data.storage.specificity import compute_specificity
from regrex.data.targets.specificity import (
    _gini_1d,
    aggregate_target,
    apply_std_rule,
    compute_gini,
    compute_proportion,
)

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
    assert g.dtype == np.float32
    assert p.dtype == np.float32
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

    seq = rng.integers(0, 4, size=(n, 32), dtype=np.uint8)

    root = zarr.open_group(str(zarr_root), mode="w")
    stamp_schema_version(root)
    grp = root.create_group(species)
    grp.create_array("seq", data=seq)
    grp.create_array("target", data=target_3d)

    ids = np.array([f"chr1_{i}_{i + 1}" for i in range(n)], dtype="U40")
    grp.create_array("id", data=ids)

    # sequence annotation — all on chr1 so we can put everything into train.
    coords = pd.DataFrame(
        {
            "id": ids,
            "chromosome": ["chr1"] * n,
            "start": np.arange(n),
            "end": np.arange(n) + 1,
            "left_pad": np.zeros(n, dtype=int),
            "right_pad": np.zeros(n, dtype=int),
        }
    )
    publish_frame(
        str(zarr_root),
        species,
        "sequences",
        coords,
        description="Test sequence annotation.",
        variables={"left_pad": "Test variable left_pad.", "right_pad": "Test variable right_pad."},
        produced_by="test fixture",
    )
    publish_frame(
        str(zarr_root),
        species,
        "tracks",
        pd.DataFrame({"track_id": [f"ct_{i}" for i in range(f)]}),
        description="Test tracks annotation.",
        produced_by="test fixture",
    )

    return {
        "zarr_root": zarr_root,
        "species": species,
        "n_broad": n // 2,
        "n_specific": n // 2,
        "ids": ids,
    }


# ---------------------------------------------------------------------------
# Compute + native-table integration
# ---------------------------------------------------------------------------


def test_compute_specificity_end_to_end(specific_zarr):
    # Threshold 0.0 (mean itself) reliably separates the fixture's bimodal Gini
    # distribution (broad ~0.0, specific ~0.75); the standard 1-std threshold
    # would require a more heavy-tailed distribution to trigger.
    df, meta = compute_specificity(
        zarr_root=specific_zarr["zarr_root"],
        species=specific_zarr["species"],
        method="gini",
        rule="std",
        std_threshold=0.0,
    )

    assert list(df.columns) == ["id", "specificity", "method", "is_specific"]
    assert len(df) == specific_zarr["n_broad"] + specific_zarr["n_specific"]
    assert (df["method"] == "gini").all()

    # Specific sequences (second half) should have much higher Gini than broad ones.
    broad_scores = df["specificity"].to_numpy()[: specific_zarr["n_broad"]]
    specific_scores = df["specificity"].to_numpy()[specific_zarr["n_broad"] :]
    assert specific_scores.mean() > broad_scores.mean() + 0.3

    # is_specific should flag exactly the specific half at threshold 0.
    flagged = df["is_specific"].to_numpy()
    n_flagged_specific = flagged[specific_zarr["n_broad"] :].sum()
    n_flagged_broad = flagged[: specific_zarr["n_broad"]].sum()
    assert n_flagged_specific == specific_zarr["n_specific"]
    assert n_flagged_broad == 0

    # Metadata provenance is populated.
    assert meta["method"] == "gini"
    assert meta["rule"] == "std"
    assert meta["std_threshold"] == 0.0
    assert meta["n_total"] == len(df)


@pytest.mark.parametrize(
    ("target_shape", "id_shape"),
    [
        ((4, 1, 2), (3,)),
        ((4, 1, 2), (5,)),
        ((4, 1, 2), (4, 1)),
        ((4, 1, 2), ()),
        ((4, 2), (4,)),
        ((4, 1, 2, 1), (4,)),
        ((), (4,)),
    ],
    ids=["short-ids", "long-ids", "2d-ids", "scalar-id", "2d-target", "4d-target", "scalar-target"],
)
def test_compute_specificity_rejects_mismatched_population_shapes(tmp_path, target_shape, id_shape, caplog):
    zarr_root = tmp_path / "malformed.zarr"
    grp = zarr.open_group(str(zarr_root), mode="w").create_group("human")
    grp.create_array("target", data=np.ones(target_shape, dtype=np.float32))
    grp.create_array("id", data=np.arange(np.prod(id_shape, dtype=int)).astype("U20").reshape(id_shape))

    with pytest.raises(ValueError, match="must have shapes"):
        compute_specificity(zarr_root, "human", chunk_size=2)

    assert "same N" in caplog.text


def test_compute_specificity_unknown_method_raises(specific_zarr):
    with pytest.raises(ValueError, match="Unknown method"):
        compute_specificity(
            zarr_root=specific_zarr["zarr_root"],
            species=specific_zarr["species"],
            method="entropy",  # type: ignore[arg-type]
        )


def test_compute_specificity_chunking_matches_full(specific_zarr):
    """Streaming in small chunks must give identical scores/flags to one big read."""
    df_full, _ = compute_specificity(
        zarr_root=specific_zarr["zarr_root"],
        species=specific_zarr["species"],
        method="gini",
        rule="std",
        std_threshold=0.5,
        chunk_size=10_000,  # larger than N -> single block
    )
    df_chunked, meta = compute_specificity(
        zarr_root=specific_zarr["zarr_root"],
        species=specific_zarr["species"],
        method="gini",
        rule="std",
        std_threshold=0.5,
        chunk_size=7,  # forces many uneven blocks
    )

    np.testing.assert_allclose(df_full["specificity"].to_numpy(), df_chunked["specificity"].to_numpy(), rtol=0, atol=0)
    np.testing.assert_array_equal(df_full["is_specific"].to_numpy(), df_chunked["is_specific"].to_numpy())
    assert meta["chunk_size"] == 7


def test_compute_specificity_invalid_chunk_size_raises(specific_zarr):
    with pytest.raises(ValueError, match="chunk_size"):
        compute_specificity(
            zarr_root=specific_zarr["zarr_root"],
            species=specific_zarr["species"],
            chunk_size=0,
        )


# ---------------------------------------------------------------------------
# Integration: SingleSpecieDataset with specificity_filter
# ---------------------------------------------------------------------------


def _write_specificity_table(specific_zarr, std_threshold: float = 0.0):
    # Threshold 0.0 flags the fixture's specific half deterministically; see
    # test_compute_specificity_end_to_end for rationale.
    df, _meta = compute_specificity(
        zarr_root=specific_zarr["zarr_root"],
        species=specific_zarr["species"],
        method="gini",
        rule="std",
        std_threshold=std_threshold,
    )
    set_annotation_variables(
        specific_zarr["zarr_root"],
        specific_zarr["species"],
        "sequences",
        {
            "specificity_score": AnnotationVariable(
                df["specificity"].to_numpy(), description="Test specificity score."
            ),
            "is_specific": AnnotationVariable(df["is_specific"].to_numpy(), description="Test specificity flag."),
        },
        produced_by="test fixture",
    )
    return df, None


def test_dataset_filter_reduces_indices_to_specific_only(specific_zarr):
    df, _ = _write_specificity_table(specific_zarr)
    n_specific = int(df["is_specific"].sum())

    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": [],
        "test_chroms": [],
        "specificity_filter": {"enabled": True},
    }

    dataset = SingleSpecieDataset(
        zarr_root=specific_zarr["zarr_root"],
        split="train",
        species=specific_zarr["species"],
        split_config=split_config,
    )

    assert len(dataset) == n_specific
    # All kept indices point to rows flagged specific.
    kept_flags = df["is_specific"].to_numpy()[dataset.indices]
    assert kept_flags.all()


def test_dataset_filter_disabled_is_noop(specific_zarr):
    _write_specificity_table(specific_zarr)

    n_total = len(specific_zarr["ids"])
    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": [],
        "test_chroms": [],
        "specificity_filter": {"enabled": False},
    }

    dataset = SingleSpecieDataset(
        zarr_root=specific_zarr["zarr_root"],
        split="train",
        species=specific_zarr["species"],
        split_config=split_config,
    )
    assert len(dataset) == n_total


def test_dataset_filter_respects_apply_to(specific_zarr):
    df, _ = _write_specificity_table(specific_zarr)
    n_specific = int(df["is_specific"].sum())
    n_total = len(specific_zarr["ids"])

    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": [],
        "test_chroms": [],
        "specificity_filter": {"enabled": True, "apply_to": ["train"]},
    }

    train_ds = SingleSpecieDataset(
        zarr_root=specific_zarr["zarr_root"],
        split="train",
        species=specific_zarr["species"],
        split_config=split_config,
    )
    assert len(train_ds) == n_specific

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
        zarr_root=specific_zarr["zarr_root"],
        split="val",
        species=specific_zarr["species"],
        split_config=split_config_val,
    )
    assert len(val_ds) == n_total


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_filter_preserves_explicitly_empty_chromosome_split(specific_zarr, split):
    _write_specificity_table(specific_zarr)
    dataset = SingleSpecieDataset(
        zarr_root=specific_zarr["zarr_root"],
        species=specific_zarr["species"],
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
    with pytest.raises(ValueError, match="run scripts/compute_specificity.py"):
        SingleSpecieDataset(
            zarr_root=specific_zarr["zarr_root"],
            split="train",
            species=specific_zarr["species"],
            split_config=split_config,
        )
