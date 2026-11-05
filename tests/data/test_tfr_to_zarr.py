"""Unit tests for the TFRecord -> zarr converter (regrex.data.preparation.tfr_to_zarr)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
import zarr
from pyfaidx import Fasta
from torch.utils.data import DataLoader

from regrex.data.loading.zarr_dataset import SingleSpecieDataset
from regrex.data.preparation.tfr_to_zarr import (
    _build_fold_split_map,
    _join,
    _target_invalid_counts,
    assign_dataset_splits_from_folds,
    convert_species,
    decode_sequence,
    decode_target,
    extract_padded_indices,
)
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.dataset_store import UnsupportedDatasetError
from regrex.utils.remote_paths import is_remote
from regrex.utils.sequence_encoding import N_INDEX, seq_to_indices
from tests.data.store_helpers import make_store


def test_format2_rejected_before_replacing_arrays(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "statistics.json").write_text(
        json.dumps({"seq_length": 8, "num_targets": 1, "target_length": 2, "pool_width": 4})
    )
    (source / "targets.txt").write_text("identifier\ntrack-a\n")
    (source / "sequences.bed").write_text("chr1\t0\t8\tfold0\n")
    store = tmp_path / "format2.zarr"
    root = zarr.open_group(str(store), mode="w", zarr_format=2)
    root.create_group("human").create_array("seq", data=seq_to_indices("ACGTACGT")[None, :])
    before = {p.relative_to(store): p.read_bytes() for p in store.rglob("*") if p.is_file()}
    with pytest.raises(UnsupportedDatasetError, match="Zarr format 3; found format 2"):
        convert_species(
            source,
            "human",
            None,
            store,
            source="borzoi",
            input_length=8,
            bin_size=4,
            split_map={"fold0": "train"},
            verify_every=0,
        )
    assert {p.relative_to(store): p.read_bytes() for p in store.rglob("*") if p.is_file()} == before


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


def test_target_invalid_counts_follow_the_bin_grid():
    """16 input bins -> 7 target bins: the target starts at bp 512, so 550 bp of padding reaches its first bin."""
    assert _target_invalid_counts(550, 0, 2048, 7, 128) == (1, 0)
    assert _target_invalid_counts(512, 0, 2048, 7, 128) == (0, 0)
    with pytest.raises(ValueError, match="incompatible"):
        _target_invalid_counts(0, 0, 2048, 17, 128)


@pytest.mark.parametrize("right_pad, expected", [(600, 0), (640, 0), (641, 1)])
def test_target_invalid_counts_use_the_right_crop_margin(right_pad, expected):
    """The target ends at bp 1408, leaving a 640 bp right margin, not 512 bp."""
    assert _target_invalid_counts(0, right_pad, 2048, 7, 128) == (0, expected)


@pytest.mark.parametrize("n_workers", [1, 2], ids=["serial", "parallel"])
@pytest.mark.parametrize("shift_pad", [0, 3])
def test_conversion_to_loader_preserves_padding(tmp_path, monkeypatch, n_workers, shift_pad):
    """Publish real TFRecords and load edge/interior rows, including a biological N."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("TF_NUM_INTRAOP_THREADS", "1")
    monkeypatch.setenv("TF_NUM_INTEROP_THREADS", "1")
    tf = pytest.importorskip("tensorflow")
    source = tmp_path / "source"
    shards = source / "tfrecords"
    shards.mkdir(parents=True)
    (source / "statistics.json").write_text(
        json.dumps({"seq_length": 4, "num_targets": 2, "target_length": 3, "pool_width": 2})
    )
    (source / "targets.txt").write_text("identifier\tdescription\ntrack-a\tTrack A\ntrack-b\tTrack B\n")
    (source / "sequences.bed").write_text("chr1\t0\t4\ttrain\nchr1\t6\t10\ttrain\nchr1\t12\t16\ttrain\n")
    genome = "ACGTNACGTACGTACG"
    fasta = _write_fasta(tmp_path, genome)
    sequences = np.stack(
        [seq_to_indices(".." + genome[:6]), seq_to_indices(genome[4:12]), seq_to_indices(genome[10:] + "..")]
    )
    targets = np.arange(18, dtype=np.float16).reshape(3, 3, 2)
    # Two shards exercise global row ordering and a short final shard in the process pool.
    for shard_index, rows in enumerate(((0, 1), (2,))):
        with tf.io.TFRecordWriter(str(shards / f"train-0-{shard_index}.tfr"), options="ZLIB") as writer:
            for row in rows:
                example = tf.train.Example(
                    features=tf.train.Features(
                        feature={
                            "sequence": tf.train.Feature(
                                bytes_list=tf.train.BytesList(value=[_onehot_bytes(sequences[row, 2:6])])
                            ),
                            "target": tf.train.Feature(bytes_list=tf.train.BytesList(value=[targets[row].tobytes()])),
                        }
                    )
                )
                writer.write(example.SerializeToString())

    store = tmp_path / "converted.zarr"
    summary = convert_species(
        source,
        "human",
        0,
        store,
        source="enformer",
        input_length=8,
        bin_size=2,
        fasta_path=fasta,
        shift_pad=shift_pad,
        chunk_size=1,
        verify_every=1,
        n_workers=n_workers,
    )
    assert summary["n_records"] == 3
    assert summary["verified_mismatches"] == 0
    assert summary["per_split"] == {"train": 3}
    annotation = resolve(store, "human", "sequences")
    frame = annotation.read()
    assert frame["id"].tolist() == ["chr1_0_4", "chr1_6_10", "chr1_12_16"]
    assert "gidx" not in frame
    assert frame["left_pad"].tolist() == [2, 0, 0]
    assert frame["right_pad"].tolist() == [0, 0, 2]
    assert frame["wide_left_pad"].tolist() == [2 + shift_pad, 0, 0]
    assert frame["wide_right_pad"].tolist() == [0, 0, 2 + shift_pad]
    assert frame["tgt_n_left_invalid"].tolist() == [1, 0, 0]
    assert frame["tgt_n_right_invalid"].tolist() == [0, 0, 0]
    for column in ("wide_left_pad", "wide_right_pad"):
        assert annotation.dataset()[column].attrs["description"]
    assert resolve(store, "human", "tracks").read()["track_id"].tolist() == ["track-a", "track-b"]

    dataset = SingleSpecieDataset(
        zarr_root=store, species="human", split="train", split_config={"method": "annotation"}
    )
    batch = next(iter(DataLoader(dataset, batch_size=3)))
    torch.testing.assert_close(batch["seq"], torch.from_numpy(sequences.astype(np.int64)))
    torch.testing.assert_close(batch["target"], torch.from_numpy(targets))
    content_mask = torch.ones((3, 8), dtype=torch.bool)
    content_mask[0, :2] = False
    content_mask[2, -2:] = False
    torch.testing.assert_close(batch["content_mask"], content_mask)
    target_mask = torch.ones((3, 3), dtype=torch.bool)
    target_mask[0, 0] = False
    torch.testing.assert_close(batch["target_mask"], target_mask)


def test_build_fold_split_map_cross_validation():
    labels = [f"fold{i}" for i in range(8)]
    m = _build_fold_split_map(labels, val_folds=[4], test_folds=[3])
    assert m["fold3"] == "test" and m["fold4"] == "val"
    assert all(m[f"fold{i}"] == "train" for i in (0, 1, 2, 5, 6, 7))


def test_build_fold_split_map_rejects_val_test_overlap():
    with pytest.raises(ValueError, match="both val_folds and test_folds"):
        _build_fold_split_map(["fold0", "fold1"], val_folds=[0], test_folds=[0])


def test_join_keeps_gs_url_intact():
    assert _join("gs://bucket/data", "human", "seq") == "gs://bucket/data/human/seq"
    assert is_remote("gs://bucket/x") and not is_remote("/local/x")


def test_process_shard_writes_global_indices_and_guards_short_shard(tmp_path, monkeypatch):
    """The parallel worker writes each record to gstart+j and fails loud on a short shard."""
    import zarr

    import regrex.data.preparation.tfr_to_zarr as m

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


def test_assign_dataset_splits_from_folds_rewrites_split_variable(tmp_path):
    """Regenerating 'split' from 'fold' replaces only that variable of the sequence annotation."""
    store = tmp_path / "d.zarr"
    n = 8
    sequences = pd.DataFrame(
        {
            "id": [f"w{i}" for i in range(n)],
            "chromosome": ["chr1"] * n,
            "start": list(range(n)),
            "end": [s + 1 for s in range(n)],
            "fold": [f"fold{i % 4}" for i in range(n)],
        }
    )
    make_store(store, species="human", n_sequences=n, sequences=sequences)

    counts = assign_dataset_splits_from_folds(store, "human", val_folds=[1], test_folds=[2])

    frame = resolve(store, "human", "sequences").read()
    assert set(frame.loc[frame["fold"] == "fold1", "split"]) == {"val"}
    assert set(frame.loc[frame["fold"] == "fold2", "split"]) == {"test"}
    assert set(frame.loc[frame["fold"].isin(["fold0", "fold3"]), "split"]) == {"train"}
    assert counts == {"val": 2, "test": 2, "train": 4}
    # The rewritten variable carries role "split" and a description; "fold" (raw labels, not
    # necessarily train/val/test) is untouched and keeps its own, non-split, role.
    ds = resolve(store, "human", "sequences").dataset()
    assert ds["split"].attrs["role"] == "split"
    assert ds["split"].attrs["description"]
    assert ds["fold"].attrs.get("role") is None


def test_stored_seq_and_pads_reports_flank_fill_at_a_contig_start(tmp_path):
    """The stored row is the central window extended by shift_pad; only the flank beyond the contig is fill."""
    from regrex.data.preparation.tfr_to_zarr import SOURCE_SPECS, _stored_seq_and_pads

    fasta = tmp_path / "g.fa"
    fasta.write_text(">chr1\n" + "ACGT" * 500 + "\n")
    fa = Fasta(str(fasta))
    spec = SOURCE_SPECS["borzoi"]
    stored, left_pad, right_pad, wide_left, wide_right = _stored_seq_and_pads(
        fa, spec, b"", "chr1", 0, 100, 100, 100, 8
    )
    assert (left_pad, right_pad, wide_left, wide_right) == (0, 0, 8, 0)
    assert stored.shape == (116,)
    np.testing.assert_array_equal(stored[8:108], seq_to_indices("ACGT" * 25))
    # Interior record: no fill, flank is genomic sequence.
    stored, left_pad, right_pad, wide_left, wide_right = _stored_seq_and_pads(
        fa, spec, b"", "chr1", 1000, 1100, 100, 100, 8
    )
    assert (left_pad, right_pad, wide_left, wide_right) == (0, 0, 0, 0)
    np.testing.assert_array_equal(stored, seq_to_indices(("ACGT" * 500)[992:1108]))
    fa.close()
