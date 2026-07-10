"""
MPRA (Massively Parallel Reporter Assay) module.

Components
----------
:class:`~regrex.mpra.mpra_dataset.MPRADataset`
    PyTorch Dataset — loads integer-encoded sequences and float32 activity
    targets from in-memory arrays.

:func:`~regrex.mpra.lightning_datamodule.collate_mpra`
    Collate function that pads variable-length sequences to the batch maximum.

:class:`~regrex.mpra.lightning_datamodule.MPRADataModule`
    PyTorch Lightning DataModule — reads a CSV/TSV file, splits into
    train / val / test subsets, and serves padded mini-batches.

:class:`~regrex.mpra.mpra_model.MPRABaseModel`
    Sequence-to-activity model: pretrained feature extractor + linear head.

:func:`~regrex.mpra.mpra_model.create_mpra_model`
    Hydra-compatible factory that builds :class:`MPRABaseModel` from a feature
    extractor name.

:class:`~regrex.mpra.lightning_mpra.MPRALightningModule`
    Lightning module wrapping :class:`MPRABaseModel` with the training loop,
    loss logging, and per-track Pearson-correlation metrics.
"""

from regrex.mpra.lightning_datamodule import MPRADataModule, collate_mpra
from regrex.mpra.lightning_mpra import MPRALightningModule
from regrex.mpra.mpra_dataset import MPRADataset
from regrex.mpra.mpra_model import MPRABaseModel, create_mpra_model

__all__ = [
    "MPRADataset",
    "collate_mpra",
    "MPRADataModule",
    "MPRABaseModel",
    "create_mpra_model",
    "MPRALightningModule",
]
