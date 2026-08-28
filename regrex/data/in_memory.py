"""In-memory tensor datasets and datamodules for synthetic or prebatched experiments."""

from __future__ import annotations

from collections.abc import Sequence

import lightning as L
import torch
from torch.utils.data import DataLoader, Dataset

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


class InMemorySequenceDataset(Dataset):
    """Dictionary-style dataset backed by tensors already resident in memory."""

    def __init__(
        self,
        sequences: torch.Tensor,
        targets: torch.Tensor,
        celltype_names: Sequence[str],
        *,
        content_mask: torch.Tensor | None = None,
    ) -> None:
        if sequences.ndim != 2:
            msg = f"sequences must have shape (N, L), got {tuple(sequences.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        if sequences.dtype != torch.int64:
            msg = f"sequences must use torch.int64 integer encoding, got {sequences.dtype}"
            logger.error(msg)
            raise TypeError(msg)
        if targets.ndim != 3:
            msg = f"targets must have shape (N, output_bins, C), got {tuple(targets.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        if sequences.shape[0] != targets.shape[0]:
            msg = (
                "sequences and targets must have the same leading dimension, "
                f"got {sequences.shape[0]} and {targets.shape[0]}"
            )
            logger.error(msg)
            raise ValueError(msg)
        if content_mask is not None and content_mask.shape != sequences.shape:
            msg = f"content_mask shape {tuple(content_mask.shape)} must match sequences {tuple(sequences.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        self._sequences = sequences
        self._targets = targets
        self._content_mask = content_mask
        self._celltype_names = list(celltype_names)
        if not self._celltype_names:
            msg = "celltype_names must be non-empty"
            logger.error(msg)
            raise ValueError(msg)
        if targets.shape[-1] != len(self._celltype_names):
            msg = f"targets carry {targets.shape[-1]} tracks but celltype_names has {len(self._celltype_names)} entries"
            logger.error(msg)
            raise ValueError(msg)

    @property
    def celltype_names(self) -> list[str]:
        """Output track names surfaced to training orchestration."""
        return self._celltype_names

    def __len__(self) -> int:
        return int(self._sequences.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        batch = {"seq": self._sequences[idx], "target": self._targets[idx]}
        if self._content_mask is not None:
            batch["content_mask"] = self._content_mask[idx]
        return batch


class InMemorySequenceDataModule(L.LightningDataModule):
    """A small Lightning datamodule for tensor-backed single-species experiments."""

    def __init__(
        self,
        *,
        train_sequences: torch.Tensor,
        train_targets: torch.Tensor,
        target_names: Sequence[str],
        batch_size: int = 64,
        val_sequences: torch.Tensor | None = None,
        val_targets: torch.Tensor | None = None,
        test_sequences: torch.Tensor | None = None,
        test_targets: torch.Tensor | None = None,
        train_content_mask: torch.Tensor | None = None,
        val_content_mask: torch.Tensor | None = None,
        test_content_mask: torch.Tensor | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = False,
        shuffle: bool = True,
    ) -> None:
        super().__init__()
        if batch_size <= 0:
            msg = f"batch_size must be positive, got {batch_size}"
            logger.error(msg)
            raise ValueError(msg)
        if num_workers < 0:
            msg = f"num_workers must be non-negative, got {num_workers}"
            logger.error(msg)
            raise ValueError(msg)

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.target_names = list(target_names)
        _validate_optional_split("val", val_sequences, val_targets)
        _validate_optional_split("test", test_sequences, test_targets)
        _validate_optional_mask("val", val_sequences, val_content_mask)
        _validate_optional_mask("test", test_sequences, test_content_mask)
        for split, sequences, targets in (
            ("val", val_sequences, val_targets),
            ("test", test_sequences, test_targets),
        ):
            if sequences is not None and targets is not None:
                _validate_split_geometry(
                    split,
                    sequences,
                    targets,
                    train_sequences=train_sequences,
                    train_targets=train_targets,
                )

        self.train_dataset = InMemorySequenceDataset(
            train_sequences,
            train_targets,
            self.target_names,
            content_mask=train_content_mask,
        )
        self.val_dataset = (
            InMemorySequenceDataset(val_sequences, val_targets, self.target_names, content_mask=val_content_mask)
            if val_sequences is not None and val_targets is not None
            else None
        )
        self.test_dataset = (
            InMemorySequenceDataset(test_sequences, test_targets, self.target_names, content_mask=test_content_mask)
            if test_sequences is not None and test_targets is not None
            else None
        )

    def setup(self, stage: str | None = None) -> None:  # noqa: ARG002
        """Datasets are already materialized in memory; setup is a no-op."""
        return

    def _loader(self, dataset: Dataset | None, *, shuffle: bool, drop_last: bool) -> DataLoader | None:
        if dataset is None:
            return None
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def train_dataloader(self) -> DataLoader:
        loader = self._loader(self.train_dataset, shuffle=self.shuffle, drop_last=self.drop_last)
        if loader is None:
            msg = "train_dataset is unexpectedly missing"
            logger.error(msg)
            raise RuntimeError(msg)
        return loader

    def val_dataloader(self) -> DataLoader | None:
        return self._loader(self.val_dataset, shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader | None:
        return self._loader(self.test_dataset, shuffle=False, drop_last=False)


def _validate_optional_split(
    split: str,
    sequences: torch.Tensor | None,
    targets: torch.Tensor | None,
) -> None:
    """Require optional split sequences and targets to be supplied together."""
    if (sequences is None) != (targets is None):
        msg = f"{split}_sequences and {split}_targets must be provided together"
        logger.error(msg)
        raise ValueError(msg)


def _validate_optional_mask(
    split: str,
    sequences: torch.Tensor | None,
    content_mask: torch.Tensor | None,
) -> None:
    """Reject a mask for a split that has no sequence tensors."""
    if content_mask is not None and sequences is None:
        msg = f"{split}_content_mask requires the corresponding {split}_sequences and {split}_targets"
        logger.error(msg)
        raise ValueError(msg)


def _validate_split_geometry(
    split: str,
    sequences: torch.Tensor,
    targets: torch.Tensor,
    *,
    train_sequences: torch.Tensor,
    train_targets: torch.Tensor,
) -> None:
    """Keep sequence and target geometry consistent across in-memory splits."""
    if sequences.shape[1:] != train_sequences.shape[1:]:
        msg = (
            f"{split} sequence geometry {tuple(sequences.shape[1:])} does not match "
            f"training geometry {tuple(train_sequences.shape[1:])}"
        )
        logger.error(msg)
        raise ValueError(msg)
    if targets.shape[1:] != train_targets.shape[1:]:
        msg = (
            f"{split} target geometry {tuple(targets.shape[1:])} does not match "
            f"training geometry {tuple(train_targets.shape[1:])}"
        )
        logger.error(msg)
        raise ValueError(msg)
