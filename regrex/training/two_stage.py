"""Reload the best probe checkpoint and fine-tune with a fresh optimizer and trainer."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import lightning as L
import torch.nn as nn

from regrex.training.freezing import unfreeze_named_groups
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def run_second_stage[ModuleT: L.LightningModule](
    *,
    stage1_best_ckpt: str,
    module_class: type[ModuleT],
    second_stage_lr: float,
    second_stage_epochs: int,
    unfreeze_groups: list[str],
    datamodule: L.LightningDataModule,
    make_trainer: Callable[[int], L.Trainer],
) -> tuple[ModuleT, L.Trainer]:
    """Reload the best Stage-1 checkpoint, expand its policy, and fit Stage 2.

    Args:
        stage1_best_ckpt: Trusted Lightning checkpoint selected by Stage 1.
        module_class: Lightning module class used to reload the checkpoint.
        second_stage_lr: Learning rate for a fresh optimizer over trainable parameters.
        second_stage_epochs: Independent epoch budget for Stage 2.
        unfreeze_groups: Named freezing groups to train in addition to Stage 1's groups.
        datamodule: Data module reused from Stage 1.
        make_trainer: Factory creating a trainer with fresh callbacks for the epoch budget.

    Returns:
        The Stage-2 model and trainer for subsequent evaluation or checkpointing.

    Raises:
        ValueError: If Stage 1 did not produce a best checkpoint.
    """
    if not stage1_best_ckpt or not Path(stage1_best_ckpt).is_file():
        message = (
            f"Stage 1 produced no best checkpoint at '{stage1_best_ckpt}'; cannot start Stage 2. "
            "Configure a ModelCheckpoint callback (with a monitored metric) for Stage 1."
        )
        logger.error(message)
        raise ValueError(message)

    logger.info("Stage 2: reloading best Stage-1 checkpoint '%s' at lr=%s", stage1_best_ckpt, second_stage_lr)
    model = module_class.load_from_checkpoint(stage1_best_ckpt, learning_rate=second_stage_lr, weights_only=False)
    policy = getattr(model, "finetune_policy", None)
    set_policy = getattr(model, "set_finetune_policy", None)
    if policy is not None and callable(set_policy):
        set_policy(policy.with_additional_trainable_groups(unfreeze_groups))
    else:
        unfreeze_named_groups(cast(nn.Module, model.model), unfreeze_groups)

    trainer = make_trainer(second_stage_epochs)
    logger.info("Stage 2: fitting for up to %s epochs (unfroze %s)", second_stage_epochs, unfreeze_groups)
    trainer.fit(model, datamodule=datamodule)
    return model, trainer
