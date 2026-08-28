"""
Main training script using PyTorch Lightning and Hydra.

This module provides a modular training pipeline that supports both training from scratch
and finetuning pretrained models. The mode is determined automatically by the presence of
a ``finetuning`` section in the config:

* **Training from scratch** (default): uses ``conf/config_train.yaml``. Models are
  instantiated via a factory function referenced by ``_target_`` in the model config.
* **Finetuning**: pass ``--config-name config_finetune`` (or any config with a
    ``finetuning`` section). The pretrained model is loaded, optionally adapted when its
    prediction interface changes, and selectively frozen according to the config.

To add a new model for training from scratch:

1. Create a factory function (e.g., ``create_my_model(target_names, ...)``)
2. Create a config file in ``conf/model/my_model.yaml`` with ``_target_:`` pointing to the factory
3. Use it: ``uv run python regrex/train.py model=my_model``

To finetune a pretrained model::

    uv run python regrex/train.py --config-name config_finetune
    uv run python regrex/train.py --config-name config_finetune_borzoi

**Two-stage finetuning** (optional): add a ``two_stage`` block to a finetuning config to
run a frozen-backbone head probe (Stage 1) followed by a reload-best + unfreeze + continue
pass (Stage 2), matching the lentiMPRA reference recipe. Stage 1 uses the normal
``finetuning.policy`` (e.g. ``head_only``) and ``trainer.max_epochs``; then
the best Stage-1 checkpoint is reloaded, ``unfreeze_groups`` are unfrozen, and the whole
model is trained for ``second_stage_epochs`` at ``second_stage_lr`` (see
:func:`regrex.training.two_stage.run_second_stage`)::

    two_stage:
      enabled: true
      second_stage_lr: 1e-5
      second_stage_epochs: 50
      unfreeze_groups: [encoder]

This module is a thin ``@hydra.main`` adapter: the full implementation lives in
:func:`regrex.training.runner.run_training`, shared with
:class:`regrex.experiments.training.TrainingExperiment` (``TrainingExperiment.train(...)`` /
``.finetune(...)``) so notebooks and the CLI run the exact same training loop.
"""

import hydra
from dotenv import load_dotenv
from omegaconf import DictConfig

from regrex.training.runner import (
    TrainingResult,
    _instantiate_callbacks,
    _run_inloop_test,
    _validate_two_stage_config,
    run_training,
)
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

# Backwards-compatible re-exports: these helpers now live in ``regrex.training.runner``
# (shared with ``TrainingExperiment``), but existing tests and call sites import them from
# this module.
__all__ = [
    "TrainingResult",
    "_instantiate_callbacks",
    "_run_inloop_test",
    "_validate_two_stage_config",
    "main",
    "run_training",
]


@hydra.main(version_base=None, config_path="../conf", config_name="config_train")
def main(cfg: DictConfig) -> TrainingResult:
    """Main entry point for training and finetuning: a thin adapter over ``run_training``."""
    load_dotenv()
    return run_training(cfg)


if __name__ == "__main__":
    main()
