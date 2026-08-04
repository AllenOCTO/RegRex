"""Unit tests for the TFRecord -> zarr converter (regrex.data.tfr_to_zarr)."""

import numpy as np
import pytest
from pyfaidx import Fasta

from regrex.data.tfr_to_zarr import (
    _build_fold_split_map,
    _is_remote,
    _join,
    _target_invalid_counts,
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


def test_target_invalid_counts_use_centered_target_geometry():
    """Only input padding that reaches the centered target invalidates bins."""
    input_length = 524_288
    target_bins = 6_144
    bin_size = 32

    assert _target_invalid_counts(153_840, 0, input_length, target_bins, bin_size) == (0, 0)
    assert _target_invalid_counts(163_841, 163_872, input_length, target_bins, bin_size) == (1, 1)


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


def test_process_shard_writes_global_indices_and_guards_short_shard(tmp_path, monkeypatch):
    """The parallel worker writes each record to gstart+j and fails loud on a short shard."""
    import zarr

    import regrex.data.tfr_to_zarr as m

    root = zarr.open_group(str(tmp_path / "d.zarr"), mode="a")
    g = root.require_group("sp")
    g.create_array("seq", shape=(10, 8), chunks=(1, 8), dtype="int8")
    g.create_array("target", shape=(10, 2, 3), chunks=(1, 2, 3), dtype="float16")

    seqs = [np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.uint8), np.array([3, 2, 1, 0, 3, 2, 1, 0], dtype=np.uint8)]
    tgts = [np.arange(6, dtype=np.float16), (np.arange(6) + 10).astype(np.float16)]
    monkeypatch.setattr(
        m, "_iter_examples", lambda shards: iter([(s.tobytes(), t.tobytes()) for s, t in zip(seqs, tgts, strict=True)])
    )

    cfg = {
        "zarr_root": str(tmp_path / "d.zarr"),
        "species": "sp",
        "source": "borzoi",
        "input_length": 8,
        "tfr_seq_length": 8,
        "target_bins": 2,
        "bin_size": 4,
        "num_targets": 3,
        "target_dtype": "float16",
        "fasta_path": None,
        "shift_pad": 0,
        "allow_extra": False,
    }
    task = ("shard.tfr", "fold0", 5, ["chr1", "chr1"], np.array([0, 100]), np.array([8, 108]), False)
    rows, mism = m._process_shard(task, cfg)
    assert mism == 0 and [r["gidx"] for r in rows] == [5, 6]
    assert rows[0]["tgt_n_left_invalid"] == rows[0]["tgt_n_right_invalid"] == 0

    gg = zarr.open_group(str(tmp_path / "d.zarr"), mode="r")["sp"]
    np.testing.assert_array_equal(gg["seq"][5], seqs[0].astype(np.int8))
    np.testing.assert_array_equal(np.asarray(gg["target"][6]), tgts[1].reshape(2, 3))

    # Too few: expected 3 records but the shard only yields 2 -> raise (would misalign).
    short = ("s.tfr", "fold0", 0, ["c", "c", "c"], np.array([0, 0, 0]), np.array([8, 8, 8]), False)
    with pytest.raises(ValueError, match="records, expected"):
        m._process_shard(short, cfg)

    # Too many: expected 1 record but the shard yields 2 -> raise (extra/duplicate record).
    extra = ("s.tfr", "fold0", 0, ["c"], np.array([0]), np.array([8]), False)
    with pytest.raises(ValueError, match="extra/duplicate"):
        m._process_shard(extra, cfg)
    # ...unless the task was deliberately truncated by `limit`.
    rows2, _ = m._process_shard(extra, {**cfg, "allow_extra": True})
    assert len(rows2) == 1


@pytest.mark.parametrize("shift_pad", [3, 32])
def test_shift_pad_preserves_central_model_input(tmp_path, shift_pad):
    """The central input_length window of a shift_pad-widened extraction is the unwidened one.

    This is what lets stochastic shift crop at offset 0 and get exactly the model input, and what
    makes widening an existing dataset safe (targets/coords stay valid).
    """
    rng = np.random.default_rng(1)
    genome = "".join(rng.choice(list("ACGT"), size=5000))
    fa = Fasta(str(_write_fasta(tmp_path, genome)))
    start, end, input_length = 2000, 2600, 1024

    narrow, lp, rp = extract_padded_indices(fa, "chr1", start, end, input_length)
    wide, _, _ = extract_padded_indices(fa, "chr1", start, end, input_length + 2 * shift_pad)

    assert wide.shape == (input_length + 2 * shift_pad,)
    np.testing.assert_array_equal(wide[shift_pad : shift_pad + input_length], narrow)
    assert (lp, rp) == (0, 0)


def test_shift_pad_central_window_matches_at_contig_start(tmp_path):
    """Same invariant where the window runs off the contig and both extractions pad."""
    genome = "ACGT" * 300  # 1200 bp
    fa = Fasta(str(_write_fasta(tmp_path, genome)))
    input_length, shift_pad = 800, 16
    # Window at the very start: both narrow and wide need left padding.
    narrow, _, _ = extract_padded_indices(fa, "chr1", 0, 200, input_length)
    wide, _, _ = extract_padded_indices(fa, "chr1", 0, 200, input_length + 2 * shift_pad)
    np.testing.assert_array_equal(wide[shift_pad : shift_pad + input_length], narrow)


def test_widen_stored_sequence_rewrites_only_seq(tmp_path):
    """End-to-end migration: seq widens, central model input is preserved, target/id untouched."""
    import pandas as pd
    import zarr

    from regrex.data.tfr_to_zarr import extract_padded_indices, widen_stored_sequence

    rng = np.random.default_rng(7)
    genome = "".join(rng.choice(list("ACGT"), size=4000))
    fasta = _write_fasta(tmp_path, genome)
    fa = Fasta(str(fasta))

    input_length, shift_pad, n = 256, 8, 5
    windows = [(500 + 300 * i, 700 + 300 * i) for i in range(n)]

    root = zarr.open_group(str(tmp_path / "d.zarr"), mode="a")
    g = root.require_group("sp")
    seq = g.create_array("seq", shape=(n, input_length), chunks=(2, input_length), dtype="int8")
    seq.attrs["shift_pad"] = 0
    for i, (s, e) in enumerate(windows):
        seq[i], _, _ = extract_padded_indices(fa, "chr1", s, e, input_length)
    tgt = g.create_array("target", shape=(n, 2, 3), chunks=(2, 2, 3), dtype="float16")
    tgt[:] = np.arange(n * 6, dtype=np.float16).reshape(n, 2, 3)
    ids = [f"chr1_{s}_{e}" for s, e in windows]
    id_arr = g.create_array("id", shape=(n,), chunks=(2,), dtype="U100")
    id_arr[:] = np.array(ids, dtype="U100")

    tables = tmp_path / "tables"
    tables.mkdir()
    pd.DataFrame(
        {"chrom": ["chr1"] * n, "start": [s for s, _ in windows], "end": [e for _, e in windows], "id": ids}
    ).to_parquet(tables / "sp_coords.parquet", index=False)

    before_seq = np.asarray(zarr.open_group(str(tmp_path / "d.zarr"), mode="r")["sp"]["seq"][:])
    before_tgt = np.asarray(zarr.open_group(str(tmp_path / "d.zarr"), mode="r")["sp"]["target"][:])

    summary = widen_stored_sequence(
        tmp_path / "d.zarr", "sp", fasta, shift_pad=shift_pad, tables_dir=tables, n_workers=1, batch_size=2
    )

    g2 = zarr.open_group(str(tmp_path / "d.zarr"), mode="r")["sp"]
    assert g2["seq"].shape == (n, input_length + 2 * shift_pad)
    assert int(g2["seq"].attrs["shift_pad"]) == shift_pad
    # The central window -- the unshifted model input -- must be byte-identical.
    np.testing.assert_array_equal(np.asarray(g2["seq"][:])[:, shift_pad : shift_pad + input_length], before_seq)
    # Everything else is left alone.
    np.testing.assert_array_equal(np.asarray(g2["target"][:]), before_tgt)
    assert [str(x) for x in g2["id"][:]] == ids
    assert summary["new_width"] == input_length + 2 * shift_pad


def test_widen_stored_sequence_rejects_coords_row_mismatch(tmp_path):
    """A coords/zarr length mismatch must fail loudly rather than mis-map windows to rows."""
    import pandas as pd
    import zarr

    from regrex.data.tfr_to_zarr import widen_stored_sequence

    fasta = _write_fasta(tmp_path, "ACGT" * 500)
    root = zarr.open_group(str(tmp_path / "d.zarr"), mode="a")
    g = root.require_group("sp")
    g.create_array("seq", shape=(3, 64), chunks=(1, 64), dtype="int8").attrs["shift_pad"] = 0
    # `target` is the row-count source of truth (it survives an interrupted widen).
    g.create_array("target", shape=(3, 2, 3), chunks=(1, 2, 3), dtype="float16")
    g.create_array("id", shape=(3,), chunks=(1,), dtype="U100")[:] = np.array(["a", "b", "c"], dtype="U100")
    tables = tmp_path / "tables"
    tables.mkdir()
    pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [64], "id": ["a"]}).to_parquet(
        tables / "sp_coords.parquet", index=False
    )
    with pytest.raises(ValueError, match="coords has 1 rows but seq has 3"):
        widen_stored_sequence(tmp_path / "d.zarr", "sp", fasta, shift_pad=4, tables_dir=tables)


def _mini_store(tmp_path, n=4, input_length=64, with_seq=True, seq_width=None, shift_pad_attr=0):
    """Build a minimal store (target/id/coords, optional seq) for widen resume tests."""
    import pandas as pd
    import zarr

    from regrex.data.tfr_to_zarr import extract_padded_indices

    genome = "".join(np.random.default_rng(3).choice(list("ACGT"), size=2000))
    fasta = _write_fasta(tmp_path, genome)
    fa = Fasta(str(fasta))
    windows = [(200 + 100 * i, 264 + 100 * i) for i in range(n)]
    g = zarr.open_group(str(tmp_path / "d.zarr"), mode="a").require_group("sp")
    g.create_array("target", shape=(n, 2, 3), chunks=(2, 2, 3), dtype="float16")[:] = np.arange(
        n * 6, dtype=np.float16
    ).reshape(n, 2, 3)
    ids = [f"chr1_{s}_{e}" for s, e in windows]
    g.create_array("id", shape=(n,), chunks=(2,), dtype="U100")[:] = np.array(ids, dtype="U100")
    if with_seq:
        w = seq_width or input_length
        arr = g.create_array("seq", shape=(n, w), chunks=(2, w), dtype="int8")
        arr.attrs["shift_pad"] = shift_pad_attr
        for i, (s, e) in enumerate(windows):
            arr[i], _, _ = extract_padded_indices(fa, "chr1", s, e, w)
    tables = tmp_path / "tables"
    tables.mkdir(exist_ok=True)
    pd.DataFrame(
        {"chrom": ["chr1"] * n, "start": [s for s, _ in windows], "end": [e for _, e in windows], "id": ids}
    ).to_parquet(tables / "sp_coords.parquet", index=False)
    return fasta, tables, windows


def test_widen_resumes_when_seq_was_deleted(tmp_path):
    """An interrupted widen leaves no seq array; the rerun rebuilds it from coords + FASTA."""
    import zarr

    from regrex.data.tfr_to_zarr import extract_padded_indices, widen_stored_sequence

    fasta, tables, windows = _mini_store(tmp_path, with_seq=False)
    # Cannot derive the model input length with seq gone -> must be told.
    with pytest.raises(ValueError, match="pass input_length"):
        widen_stored_sequence(tmp_path / "d.zarr", "sp", fasta, shift_pad=8, tables_dir=tables)

    widen_stored_sequence(tmp_path / "d.zarr", "sp", fasta, shift_pad=8, tables_dir=tables, input_length=64)

    g = zarr.open_group(str(tmp_path / "d.zarr"), mode="r")["sp"]
    assert g["seq"].shape == (4, 64 + 16) and int(g["seq"].attrs["shift_pad"]) == 8
    fa = Fasta(str(fasta))
    expected, _, _ = extract_padded_indices(fa, "chr1", *windows[0], 80)
    np.testing.assert_array_equal(np.asarray(g["seq"][0]), expected)


def test_widen_refills_partially_written_array(tmp_path):
    """A rerun over an already-widened (possibly partial) array refills rather than skipping."""
    import zarr

    from regrex.data.tfr_to_zarr import extract_padded_indices, widen_stored_sequence

    fasta, tables, windows = _mini_store(tmp_path, seq_width=80, shift_pad_attr=8)
    g = zarr.open_group(str(tmp_path / "d.zarr"), mode="r+")["sp"]
    g["seq"][3] = 0  # simulate a row the interrupted run never wrote

    widen_stored_sequence(tmp_path / "d.zarr", "sp", fasta, shift_pad=8, tables_dir=tables, input_length=64)

    g2 = zarr.open_group(str(tmp_path / "d.zarr"), mode="r")["sp"]
    fa = Fasta(str(fasta))
    expected, _, _ = extract_padded_indices(fa, "chr1", *windows[3], 80)
    np.testing.assert_array_equal(np.asarray(g2["seq"][3]), expected)  # would still be zeros if skipped
