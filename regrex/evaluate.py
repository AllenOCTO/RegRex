"""Evaluation entry point.

Runs model benchmarking / evaluation using a config-driven manifest.
Computes the same metrics used during training, writes tidy result tables,
and optionally logs to W&B.

A single manifest may mix both modes; each entry's ``entry_type`` selects its
pipeline (defaulting to ``stage1`` when omitted):

- **Stage 1** (``entry_type: stage1``): model × dataset × split benchmarking using
  :class:`~regrex.evaluation.manifest.EvalEntry`.
- **Validated-enhancer** (``entry_type: validated_enhancer_eval``): rank-based
  metrics on validated natural enhancer sequences using
  :class:`~regrex.evaluation.manifest.ValidatedEnhancerEntry`.

Usage::

    uv run python regrex/evaluate.py
    uv run python regrex/evaluate.py eval=example device=cuda:0
    uv run python regrex/evaluate.py eval=validated_enhancers_motor_cortex
"""

from pathlib import Path

import hydra
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig

from regrex.evaluation.evaluator import EvaluationResults
from regrex.evaluation.manifest import EvaluationManifest
from regrex.evaluation.reporter import log_to_wandb, write_summary, write_validated_enhancer_summary
from regrex.experiments.benchmark import BenchmarkExperiment
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

load_dotenv()


def _build_manifest(cfg: DictConfig) -> EvaluationManifest:
    """Build the unified manifest; entries dispatch per-entry on ``entry_type``."""
    return EvaluationManifest.from_config(cfg.eval)


@hydra.main(config_path="../conf", config_name="config_evaluate", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run evaluation from Hydra config.

    Thin adapter: reads the eval config into a unified manifest, delegates all
    evaluation logic to :class:`~regrex.experiments.benchmark.BenchmarkExperiment`
    (itself a facade over :func:`~regrex.evaluation.evaluator.run_evaluation`), then
    writes the artifacts for whichever evaluation modes the manifest's entries
    requested.
    """
    torch.manual_seed(cfg.get("seed", 42))

    logger.info("Starting evaluation")
    logger.info("  Device: %s", cfg.get("device", "cpu"))
    logger.info("  Output dir: %s", cfg.get("output_dir", "eval_output"))

    manifest = _build_manifest(cfg)
    experiment = BenchmarkExperiment(config=cfg, manifest=manifest)
    result = experiment.run()
    _report_results(result, cfg)

    logger.info("Evaluation complete. Results in: %s", cfg.get("output_dir", "eval_output"))


def _report_results(result: EvaluationResults | None, cfg: DictConfig) -> None:
    """Write artifacts for whichever evaluation modes produced results.

    Validated-enhancer entries yield combined tables (plus per-model and
    overall-ROC plots); Stage 1 entries yield a tidy DataFrame written as a
    summary table and optionally logged to W&B. Either or both may be present.
    """
    if result is None:
        logger.warning("No results produced — check manifest and data availability")
        return

    output_dir = Path(cfg.get("output_dir", "eval_output"))
    produced = False

    if result.validated_enhancer is not None:
        write_validated_enhancer_summary(result.validated_enhancer, output_dir)
        produced = True

    stage1 = result.stage1
    if stage1 is not None and not stage1.empty:
        write_summary(stage1, output_dir)
        logger.info("\n%s", stage1.to_string(index=False))

        wandb_cfg = cfg.get("wandb", {})
        if wandb_cfg.get("enabled", False):
            log_to_wandb(
                stage1,
                project=wandb_cfg.get("project"),
                run_name=wandb_cfg.get("run_name"),
            )
        produced = True

    if not produced:
        logger.warning("No results produced — check manifest and data availability")


if __name__ == "__main__":
    main()
