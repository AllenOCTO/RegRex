"""Evaluation entry point.

Runs model benchmarking / evaluation using a config-driven manifest.
Computes the same metrics used during training, writes tidy result tables,
and optionally logs to W&B.

Usage::

    uv run python enhancerdesigner/evaluate.py
    uv run python enhancerdesigner/evaluate.py eval=example device=cuda:0
    uv run python enhancerdesigner/evaluate.py eval=example wandb.enabled=true
"""

from pathlib import Path

import hydra
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig

from enhancerdesigner.evaluation.evaluator import run_evaluation
from enhancerdesigner.evaluation.manifest import EvalManifest
from enhancerdesigner.evaluation.reporter import log_to_wandb, write_summary
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

load_dotenv()


@hydra.main(config_path="../conf", config_name="config_evaluate", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run evaluation from Hydra config."""
    seed = cfg.get("seed", 42)
    torch.manual_seed(seed)

    logger.info("Starting evaluation")
    logger.info("  Device: %s", cfg.get("device", "cpu"))
    logger.info("  Output dir: %s", cfg.get("output_dir", "eval_output"))

    # Build manifest from config
    manifest = EvalManifest.from_config(cfg.eval)

    # Run evaluation
    results_df = run_evaluation(manifest, cfg)

    if results_df.empty:
        logger.warning("No results produced — check manifest and data availability")
        return

    # Write outputs
    output_dir = Path(cfg.get("output_dir", "eval_output"))
    write_summary(results_df, output_dir)

    # Print summary table
    logger.info("\n%s", results_df.to_string(index=False))

    # Optional W&B logging
    wandb_cfg = cfg.get("wandb", {})
    if wandb_cfg.get("enabled", False):
        log_to_wandb(
            results_df,
            project=wandb_cfg.get("project"),
            run_name=wandb_cfg.get("run_name"),
        )

    logger.info("Evaluation complete. Results in: %s", output_dir)


if __name__ == "__main__":
    main()
