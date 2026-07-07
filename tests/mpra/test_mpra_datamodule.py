"""
Unit tests for MPRADataset, collate_mpra, and MPRADataModule.

Coverage:
  MPRADataset:
    - successful construction
    - raises ValueError on sequence / target length mismatch
    - raises ValueError on target_names / num_outputs mismatch
    - __len__ returns correct count
    - __getitem__ returns correct shapes and dtypes
    - target_names and celltype_names properties
    - integer encoding: basic ACGT sequence
    - sequences with N base
    - padding character '.' is encoded as -1

  collate_mpra:
    - pads to the longest sequence in the batch
    - padding value is -1
    - target shape is (B, 1, C)

  MPRADataModule:
    - random split creates datasets with expected size fractions
    - split_col splits correctly
    - target_cols auto-discovery (all non-sequence, non-split cols)
    - explicit target_cols respected
    - val_dataloader and train_dataloader return correct shapes
    - test_dataloader returns None when test fraction is 0
    - raises ValueError when no target columns are found
"""

import numpy as np
import pandas as pd
import pytest
import torch

from regrex.mpra.lightning_datamodule import MPRADataModule, collate_mpra
from regrex.mpra.mpra_dataset import MPRADataset

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SEQS = ["ACGT", "TGCA", "NNNN", "ACGN"]
_TARGETS_2D = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
_NAMES = ["brain", "liver"]


def _make_csv(tmp_path, rows: list[dict], filename: str = "data.csv") -> str:
    """Write a CSV to *tmp_path* and return the file path string."""
    df = pd.DataFrame(rows)
    path = tmp_path / filename
    df.to_csv(path, index=False)
    return str(path)


# ---------------------------------------------------------------------------
# MPRADataset
# ---------------------------------------------------------------------------


class TestMPRADatasetConstruction:
    def test_constructs_successfully(self):
        ds = MPRADataset(_SEQS, _TARGETS_2D, _NAMES)
        assert isinstance(ds, MPRADataset)

    def test_raises_on_seq_target_length_mismatch(self):
        with pytest.raises(ValueError, match="len\\(sequences\\)"):
            MPRADataset(["ACGT"], _TARGETS_2D, _NAMES)

    def test_raises_on_target_names_mismatch(self):
        with pytest.raises(ValueError, match="len\\(target_names\\)"):
            MPRADataset(_SEQS, _TARGETS_2D, ["only_one"])

    def test_raises_on_1d_targets(self):
        with pytest.raises(ValueError, match="2-D"):
            MPRADataset(["ACGT"], np.array([1.0]), ["brain"])


class TestMPRADatasetLen:
    def test_len(self):
        ds = MPRADataset(_SEQS, _TARGETS_2D, _NAMES)
        assert len(ds) == len(_SEQS)


class TestMPRADatasetGetitem:
    @pytest.fixture
    def ds(self):
        return MPRADataset(_SEQS, _TARGETS_2D, _NAMES)

    def test_seq_shape(self, ds):
        seq, _ = ds[0]
        assert seq.shape == (4,)

    def test_seq_dtype(self, ds):
        seq, _ = ds[0]
        assert seq.dtype == torch.int64

    def test_target_shape(self, ds):
        _, target = ds[0]
        assert target.shape == (1, 2)

    def test_target_dtype(self, ds):
        _, target = ds[0]
        assert target.dtype == torch.float32

    def test_target_values(self, ds):
        _, target = ds[0]
        assert torch.allclose(target, torch.tensor([[1.0, 2.0]]))


class TestMPRADatasetProperties:
    def test_target_names(self):
        ds = MPRADataset(_SEQS, _TARGETS_2D, _NAMES)
        assert ds.target_names == _NAMES

    def test_celltype_names_alias(self):
        ds = MPRADataset(_SEQS, _TARGETS_2D, _NAMES)
        assert ds.celltype_names == ds.target_names

    def test_num_outputs(self):
        ds = MPRADataset(_SEQS, _TARGETS_2D, _NAMES)
        assert ds.num_outputs == 2


class TestMPRADatasetEncoding:
    """Verify integer encoding follows project convention (A=0, C=1, G=2, T=3, N=4, .=-1)."""

    def test_acgt_encoding(self):
        ds = MPRADataset(["ACGT"], np.array([[1.0]]), ["x"])
        seq, _ = ds[0]
        assert seq.tolist() == [0, 1, 2, 3]

    def test_n_encoding(self):
        ds = MPRADataset(["N"], np.array([[1.0]]), ["x"])
        seq, _ = ds[0]
        assert seq[0].item() == 4

    def test_padding_dot_encoding(self):
        ds = MPRADataset(["."], np.array([[1.0]]), ["x"])
        seq, _ = ds[0]
        assert seq[0].item() == -1

    def test_lowercase_sequence(self):
        ds_upper = MPRADataset(["ACGT"], np.array([[1.0]]), ["x"])
        ds_lower = MPRADataset(["acgt"], np.array([[1.0]]), ["x"])
        seq_upper, _ = ds_upper[0]
        seq_lower, _ = ds_lower[0]
        assert torch.equal(seq_upper, seq_lower)


# ---------------------------------------------------------------------------
# collate_mpra
# ---------------------------------------------------------------------------


class TestCollateMpra:
    def test_pads_to_max_length(self):
        batch = [
            (torch.tensor([0, 1, 2]), torch.zeros(1, 2)),
            (torch.tensor([3, 0]), torch.ones(1, 2)),
        ]
        seqs, _ = collate_mpra(batch)
        assert seqs.shape == (2, 3)

    def test_padding_value_is_minus_one(self):
        # Short sequence padded on the right with -1
        batch = [
            (torch.tensor([0, 1, 2]), torch.zeros(1, 2)),
            (torch.tensor([3]), torch.ones(1, 2)),
        ]
        seqs, _ = collate_mpra(batch)
        assert seqs[1, 1].item() == -1
        assert seqs[1, 2].item() == -1

    def test_target_shape(self):
        batch = [
            (torch.tensor([0]), torch.zeros(1, 3)),
            (torch.tensor([1, 2]), torch.ones(1, 3)),
        ]
        _, targets = collate_mpra(batch)
        assert targets.shape == (2, 1, 3)

    def test_seq_dtype(self):
        batch = [(torch.tensor([0, 1], dtype=torch.int64), torch.zeros(1, 2))]
        seqs, _ = collate_mpra(batch)
        assert seqs.dtype == torch.int64


# ---------------------------------------------------------------------------
# MPRADataModule
# ---------------------------------------------------------------------------


class TestMPRADataModuleRandomSplit:
    """Tests for random-split mode (split_col=None)."""

    @pytest.fixture
    def csv_path(self, tmp_path):
        rows = [{"sequence": "ACGT" * 5, "brain": float(i), "liver": float(i) * 2} for i in range(100)]
        return _make_csv(tmp_path, rows)

    def test_setup_creates_train_and_val(self, csv_path):
        dm = MPRADataModule(csv_path, val_fraction=0.1, test_fraction=0.1, seed=0)
        dm.setup(stage="train")
        assert dm.train_dataset is not None
        assert dm.val_dataset is not None

    def test_split_sizes_sum_to_total(self, csv_path):
        dm = MPRADataModule(csv_path, val_fraction=0.1, test_fraction=0.1, seed=0)
        dm.setup()
        total = len(dm.train_dataset) + len(dm.val_dataset) + (len(dm.test_dataset) if dm.test_dataset else 0)
        assert total == 100

    def test_val_fraction_respected(self, csv_path):
        dm = MPRADataModule(csv_path, val_fraction=0.2, test_fraction=0.0, seed=0)
        dm.setup()
        assert len(dm.val_dataset) == 20

    def test_no_test_split_when_fraction_zero(self, csv_path):
        dm = MPRADataModule(csv_path, val_fraction=0.1, test_fraction=0.0, seed=0)
        dm.setup()
        assert dm.test_dataset is None

    def test_test_dataloader_none_when_no_test(self, csv_path):
        dm = MPRADataModule(csv_path, val_fraction=0.1, test_fraction=0.0, seed=0)
        dm.setup()
        assert dm.test_dataloader() is None


class TestMPRADataModuleSplitCol:
    """Tests for explicit split-column mode."""

    @pytest.fixture
    def csv_path(self, tmp_path):
        rows = (
            [{"sequence": "ACGT", "brain": 1.0, "split": "train"}] * 60
            + [{"sequence": "TGCA", "brain": 2.0, "split": "val"}] * 20
            + [{"sequence": "GCGC", "brain": 3.0, "split": "test"}] * 20
        )
        return _make_csv(tmp_path, rows)

    def test_split_sizes(self, csv_path):
        dm = MPRADataModule(csv_path, split_col="split", target_cols=["brain"])
        dm.setup()
        assert len(dm.train_dataset) == 60
        assert len(dm.val_dataset) == 20
        assert len(dm.test_dataset) == 20

    def test_split_col_excluded_from_targets(self, csv_path):
        dm = MPRADataModule(csv_path, split_col="split")
        dm.setup()
        # "split" must not appear as an output track
        assert "split" not in dm.train_dataset.target_names

    def test_case_insensitive_split_labels(self, tmp_path):
        rows = [{"sequence": "ACGT", "y": 1.0, "split": "Train"}] * 10 + [
            {"sequence": "TGCA", "y": 2.0, "split": "VAL"}
        ] * 5
        path = _make_csv(tmp_path, rows, "case_test.csv")
        dm = MPRADataModule(path, split_col="split", target_cols=["y"])
        dm.setup()
        assert len(dm.train_dataset) == 10
        assert len(dm.val_dataset) == 5


class TestMPRADataModuleTargetCols:
    """Tests for target column selection."""

    @pytest.fixture
    def csv_path(self, tmp_path):
        rows = [{"sequence": "ACGT", "brain": 1.0, "liver": 2.0, "kidney": 3.0} for _ in range(20)]
        return _make_csv(tmp_path, rows)

    def test_auto_discovers_all_activity_cols(self, csv_path):
        dm = MPRADataModule(csv_path, val_fraction=0.2, test_fraction=0.0, seed=0)
        dm.setup()
        assert set(dm.train_dataset.target_names) == {"brain", "liver", "kidney"}

    def test_explicit_target_cols(self, csv_path):
        dm = MPRADataModule(
            csv_path,
            target_cols=["brain"],
            val_fraction=0.2,
            test_fraction=0.0,
            seed=0,
        )
        dm.setup()
        assert dm.train_dataset.target_names == ["brain"]

    def test_raises_when_no_target_cols(self, tmp_path):
        rows = [{"sequence": "ACGT"} for _ in range(10)]
        path = _make_csv(tmp_path, rows, "no_targets.csv")
        dm = MPRADataModule(path, val_fraction=0.2, test_fraction=0.0, seed=0)
        with pytest.raises(ValueError, match="No target columns"):
            dm.setup()


class TestMPRADataModuleDataLoaders:
    """Smoke-tests that DataLoaders produce correctly shaped batches."""

    @pytest.fixture
    def dm(self, tmp_path):
        rows = [{"sequence": f"ACGT{'N' * i}", "brain": float(i), "liver": float(i)} for i in range(40)]
        path = _make_csv(tmp_path, rows)
        dm = MPRADataModule(
            path,
            val_fraction=0.2,
            test_fraction=0.1,
            batch_size=8,
            num_workers=0,
            seed=0,
        )
        dm.setup()
        return dm

    def test_train_batch_shapes(self, dm):
        seqs, targets = next(iter(dm.train_dataloader()))
        assert seqs.ndim == 2  # (B, L)
        assert targets.ndim == 3  # (B, 1, C)
        assert targets.shape[1] == 1
        assert targets.shape[2] == 2  # brain, liver

    def test_val_batch_shapes(self, dm):
        seqs, targets = next(iter(dm.val_dataloader()))
        assert seqs.ndim == 2
        assert targets.ndim == 3

    def test_seq_padding_in_batch(self, dm):
        """Shorter sequences must be right-padded with -1."""
        seqs, _ = next(iter(dm.train_dataloader()))
        # At least one row should contain a -1 since sequences have variable length
        assert (seqs == -1).any()


class TestMPRADataModuleSeparator:
    """Separator handling, incl. an escaped tab passed on the CLI (``data.sep="\\t"``)."""

    def _make_tsv(self, tmp_path):
        rows = (
            [{"sequence": "ACGT", "brain": 1.0, "split": "train"}] * 12
            + [{"sequence": "TGCA", "brain": 2.0, "split": "val"}] * 4
            + [{"sequence": "GCGC", "brain": 3.0, "split": "test"}] * 4
        )
        path = tmp_path / "data.tsv"
        pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
        return str(path)

    def test_literal_backslash_t_is_decoded_to_tab(self, tmp_path):
        # A literal two-char "\t" (what the shell passes for data.sep="\t") must be
        # decoded to a real tab so pandas' c-engine parses the TSV correctly.
        dm = MPRADataModule(self._make_tsv(tmp_path), sep="\\t", split_col="split", target_cols=["brain"])
        dm.setup()
        assert len(dm.train_dataset) == 12
        assert len(dm.val_dataset) == 4
        assert dm.train_dataset.target_names == ["brain"]

    def test_real_tab_separator_still_works(self, tmp_path):
        dm = MPRADataModule(self._make_tsv(tmp_path), sep="\t", split_col="split", target_cols=["brain"])
        dm.setup()
        assert len(dm.train_dataset) == 12

    def test_default_comma_separator_unaffected(self, tmp_path):
        rows = [{"sequence": "ACGT", "brain": 1.0, "split": "train"}] * 10
        path = _make_csv(tmp_path, rows)
        dm = MPRADataModule(path, split_col="split", target_cols=["brain"])
        dm.setup()
        assert len(dm.train_dataset) == 10


class TestMPRADatasetAugmentation:
    """Train-time reverse-complement + random-shift augmentation (integer-encoded)."""

    def test_reverse_complement_deterministic(self):
        # AACG = [0,0,1,2]; complement [3,3,2,1]; reverse -> [1,2,3,3] = CGTT.
        ds = MPRADataset(["AACG"], np.array([[1.0]], dtype=np.float32), ["y"],
                         reverse_complement=True, augment_p=1.0)
        seq, _ = ds[0]
        assert seq.tolist() == [1, 2, 3, 3]

    def test_reverse_complement_preserves_N_and_shape(self):
        # ANGT = [0,4,2,3]; complement [3,4,1,0] (N unchanged); reverse -> [0,1,4,3].
        ds = MPRADataset(["ANGT"], np.array([[1.0]], dtype=np.float32), ["y"],
                         reverse_complement=True, augment_p=1.0)
        seq, _ = ds[0]
        assert seq.tolist() == [0, 1, 4, 3]

    def test_random_shift_is_a_rotation(self):
        ds = MPRADataset(["ACGTACGT"], np.array([[1.0]], dtype=np.float32), ["y"],
                         random_shift=True, max_shift=3, augment_p=1.0)
        orig = [0, 1, 2, 3, 0, 1, 2, 3]
        seq, _ = ds[0]
        assert len(seq) == len(orig)
        assert sorted(seq.tolist()) == sorted(orig)  # roll preserves the multiset

    def test_no_augmentation_by_default(self):
        ds = MPRADataset(["AACG"], np.array([[1.0]], dtype=np.float32), ["y"])
        assert ds[0][0].tolist() == [0, 0, 1, 2]  # unchanged

    def test_datamodule_augments_train_only(self, tmp_path):
        rows = (
            [{"sequence": "ACGT", "brain": 1.0, "split": "train"}] * 8
            + [{"sequence": "TGCA", "brain": 2.0, "split": "val"}] * 4
            + [{"sequence": "GCGC", "brain": 3.0, "split": "test"}] * 4
        )
        path = _make_csv(tmp_path, rows)
        dm = MPRADataModule(path, split_col="split", target_cols=["brain"],
                            reverse_complement=True, random_shift=True)
        dm.setup()
        assert dm.train_dataset.reverse_complement and dm.train_dataset.random_shift
        assert not dm.val_dataset.reverse_complement and not dm.val_dataset.random_shift
        assert not dm.test_dataset.reverse_complement and not dm.test_dataset.random_shift
