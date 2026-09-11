"""Hydra CLI for the shared single-stage training and fine-tuning runner.

Choose one fine-tuning policy per run: ``head_only``, ``full``, or ``custom``.
The CLI and ``TrainingExperiment`` use the same ``run_training`` implementation.
"""

import hydra
from dotenv import load_dotenv
from omegaconf import DictConfig

from regrex.training.runner import (
    TrainingResult,
    _instantiate_callbacks,
    _reject_removed_training_options,
    _run_inloop_test,
    run_training,
)

__all__ = [
    "TrainingResult",
    "_instantiate_callbacks",
    "_reject_removed_training_options",
    "_run_inloop_test",
    "main",
    "run_training",
]


@hydra.main(version_base=None, config_path="../conf", config_name="config_train")
def main(cfg: DictConfig) -> TrainingResult:
    """Run training through the shared runner after checking removed options."""
    _reject_removed_training_options(cfg)
    load_dotenv()
    return run_training(cfg)


if __name__ == "__main__":
    main()
