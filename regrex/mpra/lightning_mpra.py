"""
Lightning module for MPRA activity prediction training.

Wraps :class:`~regrex.mpra.mpra_model.MPRABaseModel` and handles the
training / validation loop, per-track Pearson-correlation logging, and
optimizer / LR-scheduler configuration via Hydra configs.

Metric key convention (matches the rest of the codebase):
    ``train__loss``, ``val__loss``, ``val__corr__{track_name}``,
    ``test__loss``, ``test__corr__{track_name}``
"""

import copy

import hydra
import lightning as L
import torch
from omegaconf import DictConfig
from torch.optim.lr_scheduler import ReduceLROnPlateau

from regrex.mpra.mpra_model import MPRABaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _pearson(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Pearson correlation between two 1-D tensors.

    Returns a scalar tensor clamped to ``[-1, 1]``.  Returns ``0.0`` for
    degenerate inputs (zero variance in either vector).
    """
    x = x - x.mean()
    y = y - y.mean()
    denom = (x.norm() * y.norm()).clamp_min(1e-8)
    return (x @ y) / denom


class MPRALightningModule(L.LightningModule):
    """
    Lightning module for MPRA activity prediction.

    The underlying :class:`~regrex.mpra.mpra_model.MPRABaseModel`
    is built via Hydra's ``instantiate`` on the ``model_config`` dict, which
    must contain a ``_target_`` key pointing to a factory function that
    accepts a ``target_names`` keyword argument (e.g.
    :func:`~regrex.mpra.mpra_model.create_mpra_model`).

    Metrics logged per epoch
    ------------------------
    * ``train__loss`` — training loss (e.g. MSE).
    * ``val__loss``   — validation loss.
    * ``val__corr__{name}`` — validation Pearson correlation for each output track.
    * ``test__loss`` / ``test__corr__{name}`` — test loss and Pearson (test phase).

    Parameters
    ----------
    target_names:
        Names of the MPRA output tracks (length must equal ``num_outputs``).
    model_config:
        Hydra-instantiable config dict for the model.  Must include
        ``_target_``.  ``target_names`` is injected at runtime.
    optimizer_config:
        Hydra config for the optimizer (e.g. ``torch.optim.AdamW``).
    scheduler_config:
        Hydra config for the LR scheduler.
    loss_fn_config:
        Hydra config for the loss function (e.g. ``torch.nn.MSELoss``).
    learning_rate:
        Base learning rate passed to the optimizer.
    """

    def __init__(
        self,
        target_names: list[str],
        model_config: dict | DictConfig,
        optimizer_config: dict | DictConfig,
        scheduler_config: dict | DictConfig,
        loss_fn_config: dict | DictConfig,
        learning_rate: float = 1e-3,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.target_names = list(target_names)

        self.model: MPRABaseModel = hydra.utils.instantiate(
            model_config,
            target_names=target_names,
            _convert_="all",
            _recursive_=False,
        )

        # Deep-copy so Hydra mutations don't affect stored configs
        self.optimizer_config = copy.deepcopy(optimizer_config)
        self.scheduler_config = copy.deepcopy(scheduler_config)

        self.loss_fn = hydra.utils.instantiate(loss_fn_config)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the forward pass.

        Parameters
        ----------
        x:
            Integer-encoded sequence of shape ``(B, L)``.

        Returns
        -------
        torch.Tensor
            Predictions of shape ``(B, 1, num_outputs)``.
        """
        return self.model(x)

    # ------------------------------------------------------------------
    # Training / validation / test steps
    # ------------------------------------------------------------------

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """
        Run one training step.

        Parameters
        ----------
        batch:
            Tuple of ``(seqs, targets)`` where ``seqs`` has shape ``(B, L)``
            and ``targets`` has shape ``(B, 1, num_outputs)``.

        Returns
        -------
        torch.Tensor
            Scalar training loss.
        """
        seqs, targets = batch  # (B, L), (B, 1, C)
        preds = self.model(seqs)  # (B, 1, C)
        loss = self.loss_fn(preds, targets)
        self.log("train__loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        """
        Run one validation step.

        Logs ``val__loss`` and ``val__corr__{name}`` for each output track.
        """
        seqs, targets = batch  # (B, L), (B, 1, C)
        preds = self.model(seqs)  # (B, 1, C)

        loss = self.loss_fn(preds, targets)
        self.log("val__loss", loss, on_epoch=True, prog_bar=True)

        # Per-track Pearson correlation — squeeze the single-bin dimension
        preds_flat = preds.squeeze(1)  # (B, C)
        targets_flat = targets.squeeze(1)  # (B, C)
        for k, name in enumerate(self.target_names):
            corr = _pearson(preds_flat[:, k], targets_flat[:, k])
            self.log(
                f"val__corr__{name}",
                corr,
                on_epoch=True,
                prog_bar=False,
                reduce_fx="mean",
            )

    def test_step(self, batch: tuple, batch_idx: int) -> None:
        """Run one test step; log ``test__loss`` and ``test__corr__{name}`` per track."""
        seqs, targets = batch  # (B, L), (B, 1, C)
        preds = self.model(seqs)  # (B, 1, C)

        loss = self.loss_fn(preds, targets)
        self.log("test__loss", loss, on_epoch=True)

        # Per-track Pearson correlation — squeeze the single-bin dimension
        preds_flat = preds.squeeze(1)  # (B, C)
        targets_flat = targets.squeeze(1)  # (B, C)
        for k, name in enumerate(self.target_names):
            corr = _pearson(preds_flat[:, k], targets_flat[:, k])
            self.log(f"test__corr__{name}", corr, on_epoch=True, prog_bar=False, reduce_fx="mean")

    # ------------------------------------------------------------------
    # Optimizer / scheduler
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        """
        Build optimizer and LR scheduler from Hydra configs.

        ``ReduceLROnPlateau`` schedulers are automatically configured to
        monitor ``val__loss``.
        """
        # Only optimize trainable params so a frozen backbone (freeze_backbone=True,
        # i.e. probing) doesn't carry dead optimizer state. No-op when nothing is frozen.
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        optimizer = hydra.utils.instantiate(
            self.optimizer_config,
            params=trainable_params,
            lr=self.learning_rate,
        )
        # `scheduler=none` (empty group option, no _target_) means no LR schedule.
        if not self.scheduler_config or not self.scheduler_config.get("_target_"):
            return optimizer
        scheduler = hydra.utils.instantiate(
            self.scheduler_config,
            optimizer=optimizer,
        )
        if isinstance(scheduler, ReduceLROnPlateau):
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val__loss",
                    "interval": "epoch",
                },
            }
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
