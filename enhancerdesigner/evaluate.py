"""Evaluation entry point.

Runs model benchmarking / evaluation using a config-driven manifest.
Computes the same metrics used during training, writes tidy result tables,
and optionally logs to W&B.

Supports two evaluation modes, selected by the ``entry_type`` in the eval config:

- **Stage 1** (default): model × dataset × split benchmarking using
  :class:`~enhancerdesigner.evaluation.manifest.EvalEntry`.
- **Validated-enhancer**: rank-based metrics on validated natural enhancer sequences
  using :class:`~enhancerdesigner.evaluation.manifest.ValidatedEnhancerEntry`.

Usage::

    uv run python enhancerdesigner/evaluate.py
    uv run python enhancerdesigner/evaluate.py eval=example device=cuda:0
    uv run python enhancerdesigner/evaluate.py eval=validated_enhancers_motor_cortex
"""

from pathlib import Path

import hydra
import pandas as pd
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig

from enhancerdesigner.evaluation.evaluator import run_evaluation
from enhancerdesigner.evaluation.manifest import EvalManifest, ValidatedEnhancerManifest
from enhancerdesigner.evaluation.reporter import log_to_wandb, write_summary, write_validated_enhancer_summary
from enhancerdesigner.evaluation.validated_enhancers import ValidatedEnhancerResult
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

load_dotenv()


def _is_validated_enhancer_eval(cfg: DictConfig) -> bool:
    """Return True if the eval config describes validated-enhancer entries."""
    try:
        manifest_cfg = cfg.eval.get("manifest", {})
        return str(manifest_cfg.get("entry_type", "")) == "validated_enhancer_eval"
    except Exception:
        return False


def _build_manifest(cfg: DictConfig) -> EvalManifest | ValidatedEnhancerManifest:
    """Build the manifest matching the eval config's ``entry_type``."""
    if _is_validated_enhancer_eval(cfg):
        return ValidatedEnhancerManifest.from_config(cfg.eval)
    return EvalManifest.from_config(cfg.eval)


@hydra.main(config_path="../conf", config_name="config_evaluate", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run evaluation from Hydra config.

    Reads the eval config into a manifest, runs it through the single
    :func:`run_evaluation` entry point, then writes the artifacts appropriate
    to the result type.
    """
    torch.manual_seed(cfg.get("seed", 42))

    logger.info("Starting evaluation")
    logger.info("  Device: %s", cfg.get("device", "cpu"))
    logger.info("  Output dir: %s", cfg.get("output_dir", "eval_output"))

    manifest = _build_manifest(cfg)
    result = run_evaluation(manifest, cfg)
    _report_results(result, cfg)

    logger.info("Evaluation complete. Results in: %s", cfg.get("output_dir", "eval_output"))


def _report_results(result: pd.DataFrame | ValidatedEnhancerResult | None, cfg: DictConfig) -> None:
    """Write artifacts for whichever evaluation result ``run_evaluation`` returned.

    Validated-enhancer runs yield a :class:`ValidatedEnhancerResult` written as
    combined tables (plus per-model and overall-ROC plots); Stage 1 runs yield a
    tidy DataFrame written as a summary table and optionally logged to W&B.
    """
    if result is None:
        logger.warning("No results produced — check manifest and data availability")
        return

    output_dir = Path(cfg.get("output_dir", "eval_output"))

    if isinstance(result, ValidatedEnhancerResult):
        write_validated_enhancer_summary(result, output_dir)
        return

    if result.empty:
        logger.warning("No results produced — check manifest and data availability")
        return

    write_summary(result, output_dir)
    logger.info("\n%s", result.to_string(index=False))

    wandb_cfg = cfg.get("wandb", {})
    if wandb_cfg.get("enabled", False):
        log_to_wandb(
            result,
            project=wandb_cfg.get("project"),
            run_name=wandb_cfg.get("run_name"),
        )


if __name__ == "__main__":
    main()
