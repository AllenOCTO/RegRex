"""
LightningDataModule for MPRA activity prediction.

Loads sequences and activity measurements from a CSV/TSV file and provides
train / val / test :class:`~torch.utils.data.DataLoader` instances with
padded mini-batches.

Variable-length sequences are padded to the longest sequence in each batch
using the project padding value of ``-1`` (``PADDING_INDEX``), which
:func:`~regrex.utils.sequence_encoding.indices_to_onehot` maps to
``ONEHOT_PAD = [0.25, 0.25, 0.25, 0.25]``.
"""

from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from regrex.mpra.mpra_dataset import MPRADataset
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import PADDING_INDEX

logger = setup_logger(__name__)


def collate_mpra(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Collate variable-length integer-encoded sequences into a padded batch.

    Sequences shorter than the longest in the batch are right-padded with
    ``PADDING_INDEX`` (``-1``), following the project encoding convention.

    Parameters
    ----------
    batch:
        List of ``(sequence, target)`` tuples from :class:`MPRADataset`.

    Returns
    -------
    seqs:
        Padded integer-encoded sequences of shape ``(B, max_len)``,
        dtype ``torch.int64``.
    targets:
        Activity targets of shape ``(B, 1, num_outputs)``,
        dtype ``torch.float32``.

    Examples
    --------
    >>> import torch
    >>> batch = [(torch.tensor([0, 1, 2]), torch.zeros(1, 2)),
    ...          (torch.tensor([3, 0]),    torch.ones(1, 2))]
    >>> seqs, targets = collate_mpra(batch)
    >>> seqs.shape, targets.shape
    (torch.Size([2, 3]), torch.Size([2, 1, 2]))
    """
    seqs, targets = zip(*batch, strict=False)
    max_len = max(s.size(0) for s in seqs)
    padded = torch.full((len(seqs), max_len), PADDING_INDEX, dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, : s.size(0)] = s
    return padded, torch.stack(targets)


class MPRADataModule(L.LightningDataModule):
    """
    DataModule for MPRA activity prediction training.

    Loads data from a CSV (or TSV) file that must contain at minimum:

    * A sequence column (default: ``"sequence"``) with DNA strings.
    * One or more numeric columns giving per-sequence activity measurements.

    Splits are either determined by a dedicated column in the file or by
    random stratification controlled by ``val_fraction`` / ``test_fraction``.

    Parameters
    ----------
    csv_path:
        Path to the CSV / TSV data file.
    sequence_col:
        Name of the column containing DNA sequence strings.
    target_cols:
        Names of the activity columns to use as targets.  When ``None``,
        all columns except ``sequence_col`` and ``split_col`` are used.
    split_col:
        Optional column whose values are ``"train"``, ``"val"``, or
        ``"test"`` (case-insensitive).  When ``None``, samples are split
        randomly using ``val_fraction`` and ``test_fraction``.
    val_fraction:
        Fraction of data reserved for validation (only used when
        ``split_col`` is ``None``).
    test_fraction:
        Fraction of data reserved for testing (only used when
        ``split_col`` is ``None``).  Set to ``0`` to skip test split.
    batch_size:
        Samples per mini-batch.
    num_workers:
        DataLoader worker processes.
    pin_memory:
        Pin memory for faster GPU transfers.
    seed:
        Random seed for reproducible random splits.
    sep:
        Field separator for the file (``","`` for CSV, ``"\\t"`` for TSV).
    """

    def __init__(
        self,
        csv_path: str | Path,
        sequence_col: str = "sequence",
        target_cols: list[str] | None = None,
        split_col: str | None = None,
        val_fraction: float = 0.1,
        test_fraction: float = 0.1,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        seed: int = 42,
        sep: str = ",",
        reverse_complement: bool = False,
        random_shift: bool = False,
        max_shift: int = 15,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.csv_path = Path(csv_path)
        self.sequence_col = sequence_col
        self.target_cols = list(target_cols) if target_cols is not None else None
        self.split_col = split_col
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.seed = seed
        self.sep = sep
        # Train-only augmentation (val/test never augmented).
        self.reverse_complement = reverse_complement
        self.random_shift = random_shift
        self.max_shift = max_shift

        self.train_dataset: MPRADataset | None = None
        self.val_dataset: MPRADataset | None = None
        self.test_dataset: MPRADataset | None = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self, stage: str | None = None) -> None:
        """
        Load the CSV and create :class:`MPRADataset` instances.

        Called once on every rank in distributed training.

        Parameters
        ----------
        stage:
            ``"train"``, ``"test"``, or ``None`` (both).
        """
        # Decode escape sequences so a literal ``"\t"`` passed on the command line
        # (e.g. ``data.sep="\t"``) becomes a real tab. Otherwise pandas sees a 2-char
        # separator, treats it as a regex, falls back to the python engine, and errors
        # because low_memory isn't supported there.
        sep = self.sep.encode().decode("unicode_escape") if self.sep else self.sep
        df = pd.read_csv(self.csv_path, sep=sep, low_memory=False)

        # Determine target columns
        exclude = {self.sequence_col}
        if self.split_col is not None:
            exclude.add(self.split_col)

        if self.target_cols is None:
            target_cols = [c for c in df.columns if c not in exclude]
        else:
            target_cols = self.target_cols

        if not target_cols:
            raise ValueError("No target columns found. Check target_cols / sequence_col / split_col.")

        logger.info(
            f"Loaded {len(df)} rows from {self.csv_path}. "
            f"Targets ({len(target_cols)}): {target_cols[:5]}" + ("..." if len(target_cols) > 5 else "")
        )

        # Build split indices
        if self.split_col is not None:
            labels = df[self.split_col].str.lower()
            train_mask = labels == "train"
            val_mask = labels == "val"
            test_mask = labels == "test"
        else:
            rng = np.random.default_rng(self.seed)
            idx = rng.permutation(len(df))
            n_test = int(len(df) * self.test_fraction)
            n_val = int(len(df) * self.val_fraction)
            test_indices = idx[:n_test]
            val_indices = idx[n_test : n_test + n_val]
            train_indices = idx[n_test + n_val :]

            train_mask = np.zeros(len(df), dtype=bool)  # type: ignore[assignment]
            val_mask = np.zeros(len(df), dtype=bool)  # type: ignore[assignment]
            test_mask = np.zeros(len(df), dtype=bool)  # type: ignore[assignment]
            train_mask[train_indices] = True
            val_mask[val_indices] = True
            test_mask[test_indices] = True

        logger.info(f"Split sizes — train: {train_mask.sum()}, val: {val_mask.sum()}, test: {test_mask.sum()}")

        def _make(mask, augment: bool = False) -> MPRADataset | None:
            sub = df[mask]
            if len(sub) == 0:
                return None
            return MPRADataset(
                sequences=sub[self.sequence_col].tolist(),
                targets=sub[target_cols].to_numpy(dtype=np.float32),
                target_names=target_cols,
                # Augment the train split only; val/test stay deterministic.
                reverse_complement=augment and self.reverse_complement,
                random_shift=augment and self.random_shift,
                max_shift=self.max_shift,
            )

        if stage in ("train", None):
            self.train_dataset = _make(train_mask, augment=True)
            self.val_dataset = _make(val_mask)
        if stage in ("test", None):
            self.test_dataset = _make(test_mask)

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------

    def train_dataloader(self) -> DataLoader:
        """Return the training DataLoader."""
        if self.train_dataset is None:
            raise RuntimeError("train_dataset is None — did you call setup()?")
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_mpra,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Return the validation DataLoader."""
        if self.val_dataset is None:
            raise RuntimeError("val_dataset is None — did you call setup()?")
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_mpra,
        )

    def test_dataloader(self) -> DataLoader | None:
        """Return the test DataLoader, or ``None`` if no test split exists."""
        if self.test_dataset is None:
            return None
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_mpra,
        )
