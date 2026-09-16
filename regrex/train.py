"""Hydra CLI for the shared training and fine-tuning runner.

Choose ``head_only``, ``full``, or ``custom``; optionally enable two-stage fine-tuning
to reload the best checkpoint and train additional groups with a fresh optimizer.
The CLI and ``TrainingExperiment`` use the same ``run_training`` implementation.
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
    """Run training through the shared runner after validating stage settings."""
    _validate_two_stage_config(cfg, is_finetuning=cfg.get("finetuning") is not None)
    load_dotenv()
    return run_training(cfg)


if __name__ == "__main__":
    main()
