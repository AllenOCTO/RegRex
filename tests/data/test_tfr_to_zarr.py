"""Unit tests for the TFRecord -> zarr converter (regrex.data.tfr_to_zarr)."""

import numpy as np
import pytest
from pyfaidx import Fasta

from regrex.data.tfr_to_zarr import (
    _build_fold_split_map,
    _is_remote,
    _join,
    assign_splits_from_folds,
    decode_sequence,
    decode_target,
    extract_padded_indices,
)
from regrex.utils.sequence_encoding import N_INDEX, seq_to_indices


def _onehot_bytes(indices: np.ndarray) -> bytes:
    """Basenji-style one-hot: ACGT rows are identity, N is all-zero."""
    oh = np.zeros((len(indices), 4), dtype=np.uint8)
    for i, v in enumerate(indices):
        if 0 <= v < 4:
            oh[i, v] = 1
    return oh.tobytes()


def test_decode_sequence_onehot_maps_n_to_n_index():
    idx = np.array([0, 1, 2, 3, N_INDEX, 0], dtype=np.int8)  # ACGTNA, N == all-zero row
    decoded = decode_sequence(_onehot_bytes(idx), "onehot", seq_length=len(idx))
    np.testing.assert_array_equal(decoded, idx)
    assert decoded.dtype == np.int8


def test_decode_sequence_index_passthrough():
    idx = np.array([0, 1, 2, 3, 4, 2], dtype=np.uint8)
    decoded = decode_sequence(idx.tobytes(), "index", seq_length=len(idx))
    np.testing.assert_array_equal(decoded, idx.astype(np.int8))


def test_decode_sequence_index_rejects_out_of_range_code():
    bad = np.array([0, 1, 7], dtype=np.uint8)  # 7 > N_INDEX
    with pytest.raises(ValueError, match="unexpected base encoding"):
        decode_sequence(bad.tobytes(), "index", seq_length=3)


def test_decode_sequence_onehot_wrong_length_raises():
    with pytest.raises(ValueError, match="one-hot sequence"):
        decode_sequence(b"\x00\x01", "onehot", seq_length=10)


def test_decode_target_shape_and_dtype():
    arr = (np.arange(6 * 3) / 7).astype(np.float16)
    out = decode_target(arr.tobytes(), target_bins=6, num_targets=3)
    assert out.shape == (6, 3)
    assert out.dtype == np.float16
    np.testing.assert_array_equal(out, arr.reshape(6, 3))


def test_decode_target_wrong_size_raises():
    arr = np.zeros(5, dtype=np.float16)
    with pytest.raises(ValueError, match="target has"):
        decode_target(arr.tobytes(), target_bins=6, num_targets=3)


def _write_fasta(tmp_path, seq: str, name: str = "chr1"):
    p = tmp_path / "g.fa"
    p.write_text(f">{name}\n{seq}\n")
    Fasta(str(p))  # builds .fai
    return p


def test_extract_padded_indices_central_region_matches_window(tmp_path):
    rng = np.random.default_rng(0)
    genome = "".join(rng.choice(list("ACGT"), size=400))
    fa = Fasta(str(_write_fasta(tmp_path, genome)))
    start, end, length = 150, 250, 200  # extend a 100bp window to 200bp
    idx, left_pad, right_pad = extract_padded_indices(fa, "chr1", start, end, length)
    assert idx.shape == (length,)
    assert left_pad == 0 and right_pad == 0
    off = (length - (end - start)) // 2
    np.testing.assert_array_equal(idx[off : off + (end - start)], seq_to_indices(genome[start:end]))


def test_extract_padded_indices_pads_beyond_contig_end(tmp_path):
    genome = "ACGT" * 25  # 100 bp
    fa = Fasta(str(_write_fasta(tmp_path, genome)))
    idx, left_pad, right_pad = extract_padded_indices(fa, "chr1", 0, 100, 160)
    assert idx.shape == (160,)
    assert left_pad + right_pad == 60  # 60 bp of contig-end fill
    # Contig fully spanned -> N fill (index N_INDEX), not '.' padding (-1).
    assert (idx == N_INDEX).sum() == 60


def test_build_fold_split_map_cross_validation():
    labels = [f"fold{i}" for i in range(8)]
    m = _build_fold_split_map(labels, val_folds=[4], test_folds=[3])
    assert m["fold3"] == "test" and m["fold4"] == "val"
    assert all(m[f"fold{i}"] == "train" for i in (0, 1, 2, 5, 6, 7))


def test_build_fold_split_map_rejects_val_test_overlap():
    with pytest.raises(ValueError, match="both val_folds and test_folds"):
        _build_fold_split_map(["fold0", "fold1"], val_folds=[0], test_folds=[0])


def test_assign_splits_from_folds_regenerates_column_without_arrays(tmp_path):
    """A different CV replicate is a cheap parquet rewrite -- no zarr touched."""
    import pandas as pd

    coords = pd.DataFrame({"id": ["a", "b", "c"], "fold": ["fold0", "fold3", "fold4"], "split": ["x", "x", "x"]})
    p = tmp_path / "sp_coords.parquet"
    coords.to_parquet(p, index=False)
    counts = assign_splits_from_folds(p, val_folds=[4], test_folds=[3])
    out = pd.read_parquet(p)
    assert out.loc[out.fold == "fold3", "split"].item() == "test"
    assert out.loc[out.fold == "fold4", "split"].item() == "val"
    assert out.loc[out.fold == "fold0", "split"].item() == "train"
    assert counts == {"train": 1, "test": 1, "val": 1}


def test_join_keeps_gs_url_intact():
    assert _join("gs://bucket/data", "tables", "x.parquet") == "gs://bucket/data/tables/x.parquet"
    assert _is_remote("gs://bucket/x") and not _is_remote("/local/x")
