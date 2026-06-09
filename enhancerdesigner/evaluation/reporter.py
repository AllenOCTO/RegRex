"""Reporting for evaluation results.

Writes summary artifacts (parquet table, per-track CSVs) and optionally
logs to W&B.
"""

from pathlib import Path

import pandas as pd

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def write_summary(
    results_df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Write evaluation results to parquet and CSV.

    Args:
        results_df: Tidy DataFrame from :func:`run_evaluation`.
        output_dir: Directory to write artifacts to.

    Returns:
        Path to the written parquet file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = output_dir / "summary.parquet"
    csv_path = output_dir / "summary.csv"

    results_df.to_parquet(parquet_path, index=False)
    results_df.to_csv(csv_path, index=False)

    logger.info("Wrote summary to: %s", parquet_path)
    logger.info("Wrote summary CSV to: %s", csv_path)

    return parquet_path


def log_to_wandb(
    results_df: pd.DataFrame,
    project: str | None = None,
    run_name: str | None = None,
) -> None:
    """Log evaluation metrics to W&B.

    Creates a new W&B run (or resumes) and logs each metric row as a summary
    value keyed as ``eval__{metric}__{model}``.

    Args:
        results_df: Tidy DataFrame from :func:`run_evaluation`.
        project: W&B project name.
        run_name: Optional run name.
    """
    try:
        import wandb
    except ImportError:
        logger.warning("wandb not installed, skipping W&B logging")
        return

    run = wandb.init(
        project=project or "enhancer-designer-eval",
        name=run_name or "evaluation",
        job_type="eval",
    )

    for _, row in results_df.iterrows():
        key = f"eval__{row['metric']}__{row['model']}__{row['split']}"
        run.summary[key] = row["mean"]

    # Log full table
    table = wandb.Table(dataframe=results_df)
    run.log({"eval__results": table})

    run.finish()
    logger.info("Logged results to W&B")
