"""Lightning wrapper for training a live :class:`regrex.models.base.BaseModel`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import lightning as L
import torch
import torch.nn as nn

from regrex.training.batch_utils import process_single_batch
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.models.base import BaseModel
    from regrex.training.finetune_policy import FinetunePolicy, ResolvedFinetunePolicy

logger = setup_logger(__name__)


class BaseModelFinetuneModule(L.LightningModule):
    """Train any live :class:`~regrex.models.base.BaseModel` with a shared finetune policy."""

    def __init__(
        self,
        model: BaseModel,
        *,
        loss_fn: nn.Module,
        learning_rate: float = 1e-3,
        finetune_policy: FinetunePolicy | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["model", "loss_fn", "finetune_policy"])
        self.model = model
        self.loss_fn = loss_fn
        self.learning_rate = learning_rate
        self._finetune_policy: ResolvedFinetunePolicy | None = None
        if finetune_policy is not None:
            self.set_finetune_policy(finetune_policy)

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        return self.model.target_names

    @property
    def input_length(self) -> int:
        return self.model.input_length

    @property
    def bin_size(self) -> int:
        return self.model.bin_size

    @property
    def output_bins(self) -> int:
        return self.model.output_bins

    @property
    def consumes_content_mask(self) -> bool:
        return self.model.consumes_content_mask

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        return self.model.freezing_structure

    @property
    def finetune_policy(self) -> FinetunePolicy | None:
        resolved = getattr(self, "_finetune_policy", None)
        return resolved.policy if resolved is not None else None

    def set_finetune_policy(self, policy: FinetunePolicy) -> None:
        """Resolve and apply a fine-tuning policy to the wrapped model."""
        resolved = policy.resolve(self.model)
        resolved.apply()
        logger.info(resolved.describe())
        self._finetune_policy = resolved

    def _reassert_finetune_modes(self) -> None:
        resolved = getattr(self, "_finetune_policy", None)
        if resolved is not None:
            resolved.apply_module_modes()

    def on_train_start(self) -> None:
        self._reassert_finetune_modes()

    def on_train_epoch_start(self) -> None:
        self._reassert_finetune_modes()

    def on_validation_model_train(self) -> None:
        super().on_validation_model_train()
        self._reassert_finetune_modes()

    def forward(
        self,
        seq: torch.Tensor,
        *,
        content_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.model.consumes_content_mask:
            return self.model(seq, content_mask=content_mask)
        return self.model(seq)

    def training_step(self, batch: dict[str, torch.Tensor], _batch_idx: int) -> torch.Tensor:
        loss, _, _, _ = process_single_batch(batch, self.model, self.loss_fn, self.device)
        self.log("train__loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=False)
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], _batch_idx: int) -> torch.Tensor:
        loss, _, _, _ = process_single_batch(batch, self.model, self.loss_fn, self.device)
        self.log("val__loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False)
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        trainable = [param for param in self.parameters() if param.requires_grad]
        if not trainable:
            msg = "BaseModelFinetuneModule has no trainable parameters"
            logger.error(msg)
            raise ValueError(msg)
        return torch.optim.Adam(trainable, lr=self.learning_rate)
