"""Two-stage finetuning: frozen-backbone probe, then reload-best + unfreeze + continue.

Mirrors the lentiMPRA reference recipe:

* **Stage 1** trains only the new head with the backbone frozen (via the finetuning
  ``freezing`` config) and checkpoints the best epoch.
* **Stage 2** reloads that *best* Stage-1 checkpoint, unfreezes the named backbone
  group(s), and fits again for its own epoch budget with a **fresh optimizer over the
  whole model** at ``second_stage_lr`` (encoder and head at the same LR).

This is deliberately two independent ``trainer.fit`` calls (separate epoch budgets and
fresh early-stopping / checkpointing per stage), not a single run with a mid-training
unfreeze — matching the reference so results are comparable.
"""

from collections.abc import Callable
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
    """Reload the best Stage-1 checkpoint, unfreeze, and run Stage 2.

    Args:
        stage1_best_ckpt: Path to the best Stage-1 checkpoint (from its ModelCheckpoint).
        module_class: LightningModule class to reload via ``load_from_checkpoint``.
        second_stage_lr: Learning rate for Stage 2, applied to the whole model. Passed as
            a ``learning_rate`` override so the reloaded module rebuilds its optimizer at
            this LR.
        second_stage_epochs: Max epochs for the Stage-2 fit.
        unfreeze_groups: Named ``freezing_structure`` groups to unfreeze (e.g. ``["encoder"]``).
        datamodule: The (already set up) datamodule; reused for Stage 2.
        make_trainer: Builds a *fresh* trainer (fresh callbacks/logger) given ``max_epochs``.

    Returns:
        The Stage-2 ``(model, trainer)`` — use them for the subsequent test pass.
    """
    import os

    if not stage1_best_ckpt or not os.path.isfile(stage1_best_ckpt):
        msg = (
            f"Stage 1 produced no best checkpoint at '{stage1_best_ckpt}'; cannot start Stage 2. "
            "Configure a ModelCheckpoint callback (with a monitored metric) for Stage 1."
        )
        logger.error(msg)
        raise ValueError(msg)

    logger.info(f"Stage 2: reloading best Stage-1 checkpoint '{stage1_best_ckpt}' at lr={second_stage_lr}")
    # weights_only=False: required for Lightning checkpoints that may embed non-tensor objects.
    # NOTE: weights_only=False uses pickle under the hood — only load checkpoints you trust.
    # Matches the reload precedent in interpretation/tangermeme.
    model = module_class.load_from_checkpoint(stage1_best_ckpt, learning_rate=second_stage_lr, weights_only=False)

    # Unfreeze the backbone group(s); the head is already trainable from Stage 1, so the
    # Stage-2 optimizer (built in configure_optimizers from requires_grad params) covers
    # the whole model at second_stage_lr.
    unfreeze_named_groups(cast(nn.Module, model.model), unfreeze_groups)

    # Widen the fine-tuning policy so the newly trainable groups also run in train() mode;
    # otherwise the Stage-1 policy would re-freeze them at the next epoch boundary.
    policy = getattr(model, "finetune_policy", None)
    set_policy = getattr(model, "set_finetune_policy", None)
    if policy is not None and callable(set_policy):
        set_policy(policy.with_additional_trainable_groups(unfreeze_groups))

    trainer = make_trainer(second_stage_epochs)
    logger.info(f"Stage 2: fitting for up to {second_stage_epochs} epochs (unfroze {unfreeze_groups})")
    trainer.fit(model, datamodule=datamodule)
    return model, trainer
