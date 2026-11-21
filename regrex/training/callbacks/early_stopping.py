"""Early stopping that re-checks patience at every epoch once ``min_epochs`` is met."""

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping


class MinEpochsEarlyStopping(EarlyStopping):
    """``EarlyStopping`` whose stop signal raised before ``trainer.min_epochs`` is discarded.

    Lightning's ``trainer.should_stop`` latches: when patience runs out before
    ``min_epochs``, training still stops at ``min_epochs`` even if the monitored value
    improved in between. This callback only signals a stop after an epoch ``e`` with
    ``e + 1 >= trainer.min_epochs``, so the decision is made from the patience count at
    that epoch. With validation once per epoch this is baskerville's rule
    ``stop before epoch ei when ei >= train_epochs_min and unimproved > patience`` for
    ``min_epochs = train_epochs_min`` and Lightning ``patience = patience + 1``.

    The patience count itself is unchanged and keeps accumulating before ``min_epochs``.
    """

    _trainer: L.Trainer | None = None

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str) -> None:
        """Record the trainer whose ``min_epochs`` gates the stop decision."""
        super().setup(trainer, pl_module, stage)
        self._trainer = trainer

    def _evaluate_stopping_criteria(self, current: torch.Tensor) -> tuple[bool, str | None]:
        should_stop, reason = super()._evaluate_stopping_criteria(current)
        trainer = self._trainer
        if should_stop and trainer is not None and trainer.current_epoch + 1 < (trainer.fit_loop.min_epochs or 0):
            return False, None
        return should_stop, reason
