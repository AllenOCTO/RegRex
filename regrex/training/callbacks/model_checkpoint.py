"""Model checkpointing that never ranks an epoch without a finite monitored score."""

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint


class FiniteScoreModelCheckpoint(ModelCheckpoint):
    """``ModelCheckpoint`` that skips top-k (and so best) registration for a non-finite score.

    Lightning ranks a NaN score as ``-inf`` (``mode="max"``) or ``+inf`` (``mode="min"``), so a
    run whose monitored value is NaN at every epoch so far still reports that epoch as
    ``best_model_path``. Here such an epoch gets no top-k checkpoint: ``best_model_path``
    stays empty until the first finite score. ``save_last`` checkpoints, and therefore
    resuming, are unchanged.

    The monitored value is the synchronized metric under DDP, so every rank takes the same
    decision.
    """

    def check_monitor_top_k(self, trainer: L.Trainer, current: torch.Tensor | None = None) -> bool:
        """Return ``False`` for a non-finite ``current``; otherwise defer to ``ModelCheckpoint``."""
        if current is not None and not bool(torch.isfinite(current)):
            return False
        return super().check_monitor_top_k(trainer, current)
