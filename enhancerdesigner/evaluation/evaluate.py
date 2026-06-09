"""Hydra entry point for evaluation harness runs."""

from __future__ import annotations

import hydra
from omegaconf import DictConfig, OmegaConf

from enhancerdesigner.evaluation.evaluator import run_evaluation
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


@hydra.main(version_base=None, config_path="../../conf", config_name="config_evaluate")
def main(cfg: DictConfig) -> None:
    """Run configured evaluation entries and persist summary outputs."""
    logger.info("Evaluation configuration:\n%s", OmegaConf.to_yaml(cfg))
    summary = run_evaluation(cfg=cfg)
    logger.info("Completed evaluation with %d summary rows", len(summary))


if __name__ == "__main__":
    main()
