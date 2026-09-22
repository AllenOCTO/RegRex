"""Tests for regrex.data.specificity and its integration with SingleSpecieDataset."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import zarr

from regrex.data.specificity import (
    _gini_1d,
    aggregate_target,
    apply_std_rule,
    compute_gini,
    compute_proportion,
    compute_specificity,
    load_specificity_mask,
    write_specificity_parquet,
)
from regrex.data.table_access import publish_native_table, write_coords_table
from regrex.data.zarr_dataset import SingleSpecieDataset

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
    """Toy zarr with 40 regions, T=1, F=4, deliberately mixed specificity."""
    zarr_root = tmp_path / "test.zarr"

    species = "Homo_sapiens"
    n, f = 40, 4

    rng = np.random.default_rng(0)

    # Half the regions are broad (uniform across cell types); half are
    # cell-type-specific (one-hot with noise). Broad regions -> low Gini,
    # specific regions -> high Gini.
    broad = np.abs(rng.normal(loc=1.0, scale=0.05, size=(n // 2, f))).astype(np.float32)
    specific = np.zeros((n // 2, f), dtype=np.float32)
    for i in range(n // 2):
        specific[i, i % f] = 1.0 + rng.random() * 0.1
    target_2d = np.concatenate([broad, specific], axis=0)  # (N, F)
    target_3d = target_2d[:, None, :]  # (N, 1, F)

    seq = rng.integers(0, 4, size=(n, 32), dtype=np.uint8)

    root = zarr.open_group(str(zarr_root), mode="w")
    grp = root.create_group(species)
    grp.create_array("seq", data=seq)
    tgt_arr = grp.create_array("target", data=target_3d)
    tgt_arr.attrs["celltype_names"] = [f"ct_{i}" for i in range(f)]
    grp.attrs["celltype_names"] = [f"ct_{i}" for i in range(f)]

    ids = np.array([f"chr1_{i}_{i + 1}" for i in range(n)], dtype="U40")
    grp.create_array("id", data=ids)

    # coords table — all on chr1 so we can put everything into train.
    coords = pd.DataFrame(
        {
            "chrom": ["chr1"] * n,
            "start": np.arange(n),
            "end": np.arange(n) + 1,
            "id": ids,
            "left_pad": np.zeros(n, dtype=int),
            "right_pad": np.zeros(n, dtype=int),
        }
    )
    write_coords_table(str(zarr_root), grp, coords, produced_by="test fixture")

    return {
        "zarr_root": zarr_root,
        "species": species,
        "n_broad": n // 2,
        "n_specific": n // 2,
        "ids": ids,
    }


# ---------------------------------------------------------------------------
# End-to-end compute + write + load
# ---------------------------------------------------------------------------


def test_compute_specificity_end_to_end(specific_zarr, tmp_path):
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

    # Specific regions (second half) should have much higher Gini than broad ones.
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

    # Round-trip through parquet, including custom metadata.
    out_path = tmp_path / "tables" / f"{specific_zarr['species']}_specificity.parquet"
    write_specificity_parquet(df, meta, out_path)
    assert out_path.exists()

    table = pq.read_table(out_path)
    md = table.schema.metadata or {}
    assert b"regrex_specificity" in md
    provenance = json.loads(md[b"regrex_specificity"].decode("utf-8"))
    assert provenance["method"] == "gini"
    assert provenance["rule"] == "std"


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


def test_load_specificity_mask_detects_length_mismatch(specific_zarr, tmp_path):
    species = specific_zarr["species"]
    # Sidecar with only half the rows.
    ids = specific_zarr["ids"][:5]
    df = pd.DataFrame(
        {
            "id": ids,
            "specificity": np.zeros(5, dtype=np.float32),
            "method": "gini",
            "is_specific": np.zeros(5, dtype=bool),
        }
    )
    out = tmp_path / "bad.parquet"
    df.to_parquet(out)

    zarr_group = zarr.open(str(specific_zarr["zarr_root"]), mode="r")[species]
    with pytest.raises(ValueError, match="length"):
        load_specificity_mask(out, zarr_group["id"], species=species)


def test_load_specificity_mask_detects_id_mismatch(specific_zarr, tmp_path):
    species = specific_zarr["species"]
    n = len(specific_zarr["ids"])
    # Same length but wrong ids.
    bad_ids = np.array([f"bogus_{i}" for i in range(n)], dtype="U40")
    df = pd.DataFrame(
        {
            "id": bad_ids,
            "specificity": np.zeros(n, dtype=np.float32),
            "method": "gini",
            "is_specific": np.zeros(n, dtype=bool),
        }
    )
    out = tmp_path / "bad.parquet"
    df.to_parquet(out)

    zarr_group = zarr.open(str(specific_zarr["zarr_root"]), mode="r")[species]
    with pytest.raises(ValueError, match="id mismatch"):
        load_specificity_mask(out, zarr_group["id"], species=species)


# ---------------------------------------------------------------------------
# Integration: SingleSpecieDataset with specificity_filter
# ---------------------------------------------------------------------------


def _write_sidecar(specific_zarr, std_threshold: float = 0.0):
    # Threshold 0.0 flags the fixture's specific half deterministically; see
    # test_compute_specificity_end_to_end for rationale.
    df, meta = compute_specificity(
        zarr_root=specific_zarr["zarr_root"],
        species=specific_zarr["species"],
        method="gini",
        rule="std",
        std_threshold=std_threshold,
    )
    species_group = zarr.open_group(str(specific_zarr["zarr_root"]), mode="a")[specific_zarr["species"]]
    publish_native_table(
        specific_zarr["zarr_root"],
        species_group,
        "specificity",
        df,
        produced_by="test fixture",
        provenance=meta,
    )
    return df, None


def test_dataset_filter_reduces_indices_to_specific_only(specific_zarr):
    df, _ = _write_sidecar(specific_zarr)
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
    _write_sidecar(specific_zarr)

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
    df, _ = _write_sidecar(specific_zarr)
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


def test_dataset_filter_missing_sidecar_raises(specific_zarr):
    # No sidecar written.
    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": [],
        "test_chroms": [],
        "specificity_filter": {"enabled": True},
    }
    with pytest.raises(FileNotFoundError, match="no specificity table is registered"):
        SingleSpecieDataset(
            zarr_root=specific_zarr["zarr_root"],
            split="train",
            species=specific_zarr["species"],
            split_config=split_config,
        )


def test_write_specificity_parquet_supports_fsspec_schemes_pyarrow_cannot_resolve_itself(tmp_path):
    """Regression: pq.write_table(bare_url) only resolves schemes PyArrow implements a
    filesystem for; a scheme like memory:// used to fail before the table could be registered
    (github.com/AllenOCTO/RegRex/pull/431 review)."""
    df = pd.DataFrame({"id": ["a", "b"], "specificity": [0.1, 0.2], "method": "gini", "is_specific": [True, False]})
    meta = {"method": "gini", "rule": "std"}

    out = write_specificity_parquet(df, meta, "memory://spec-write-regression/x.parquet")

    assert out == "memory://spec-write-regression/x.parquet"
    from regrex.utils.remote_paths import open_binary

    with open_binary(out) as handle:
        table = pq.read_table(handle)
    pd.testing.assert_frame_equal(table.to_pandas(), df)
    assert json.loads(table.schema.metadata[b"regrex_specificity"])["method"] == "gini"
