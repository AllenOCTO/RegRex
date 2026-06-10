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
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

from enhancerdesigner.evaluation.evaluator import run_evaluation
from enhancerdesigner.evaluation.manifest import EvalManifest, load_validated_enhancer_entry
from enhancerdesigner.evaluation.reporter import log_to_wandb, write_summary
from enhancerdesigner.evaluation.validated_enhancers import run_validated_enhancer_eval
from enhancerdesigner.models import load_model
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

load_dotenv()


def _is_validated_enhancer_eval(cfg: DictConfig) -> bool:
    """Return True if the eval config describes validated-enhancer entries."""
    try:
        entries = OmegaConf.to_container(cfg.eval.get("manifest", {}).get("entries", []), resolve=True)
        return bool(entries) and all(
            isinstance(e, dict) and e.get("entry_type") == "validated_enhancer_eval" for e in entries
        )
    except Exception:
        return False


@hydra.main(config_path="../conf", config_name="config_evaluate", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run evaluation from Hydra config."""
    seed = cfg.get("seed", 42)
    torch.manual_seed(seed)

    logger.info("Starting evaluation")
    logger.info("  Device: %s", cfg.get("device", "cpu"))
    logger.info("  Output dir: %s", cfg.get("output_dir", "eval_output"))

    if _is_validated_enhancer_eval(cfg):
        _run_validated_enhancer_mode(cfg)
    else:
        _run_stage1_mode(cfg)

    logger.info("Evaluation complete. Results in: %s", cfg.get("output_dir", "eval_output"))


def _run_stage1_mode(cfg: DictConfig) -> None:
    """Run Stage 1 model × dataset × split evaluation."""
    manifest = EvalManifest.from_config(cfg.eval)
    results_df = run_evaluation(manifest, cfg)

    if results_df.empty:
        logger.warning("No results produced — check manifest and data availability")
        return

    output_dir = Path(cfg.get("output_dir", "eval_output"))
    write_summary(results_df, output_dir)
    logger.info("\n%s", results_df.to_string(index=False))

    wandb_cfg = cfg.get("wandb", {})
    if wandb_cfg.get("enabled", False):
        log_to_wandb(
            results_df,
            project=wandb_cfg.get("project"),
            run_name=wandb_cfg.get("run_name"),
        )


def _run_validated_enhancer_mode(cfg: DictConfig) -> None:
    """Run validated-enhancer evaluation for each entry in the manifest."""
    entries_cfg = cfg.eval.manifest.entries
    for entry_cfg in entries_cfg:
        model_name = str(entry_cfg.model)
        logger.info("Loading model '%s'", model_name)
        model = load_model(model_name, device=cfg.get("device", "cpu"))
        entry = load_validated_enhancer_entry(entry_cfg=entry_cfg, model=model)
        run_validated_enhancer_eval(entry=entry, model=model, cfg=cfg)


if __name__ == "__main__":
    main()
