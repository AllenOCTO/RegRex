"""Reporting for evaluation results.

Writes summary artifacts (parquet + CSV pair) and optionally logs to W&B.
"""

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.evaluation.validated_enhancers import ValidatedEnhancerResult

logger = setup_logger(__name__)


def _stringify_list_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with list-valued cells joined with ``;`` for CSV output."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object and out[col].map(lambda v: isinstance(v, list)).any():
            out[col] = out[col].map(lambda v: ";".join(str(x) for x in v) if isinstance(v, list) else v)
    return out


def write_table(df: pd.DataFrame, output_dir: Path, name: str) -> Path:
    """Write ``df`` to ``{output_dir}/{name}.parquet`` and ``{output_dir}/{name}.csv``.

    List-valued columns are joined with ``;`` in the CSV for readability;
    parquet preserves the native list dtype.

    Args:
        df: DataFrame to write.
        output_dir: Directory to write artifacts to (created if missing).
        name: Stem for the output files (no extension).

    Returns:
        Path to the parquet file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / f"{name}.parquet"
    csv_path = output_dir / f"{name}.csv"
    df.to_parquet(parquet_path, index=False)
    _stringify_list_columns(df).to_csv(csv_path, index=False)
    logger.info("Wrote %s to: %s (+ .csv)", name, parquet_path)
    return parquet_path


def write_summary(
    results_df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Write Stage 1 evaluation results to parquet and CSV.

    Args:
        results_df: Tidy DataFrame from :func:`run_evaluation`.
        output_dir: Directory to write artifacts to.

    Returns:
        Path to the written parquet file.
    """
    return write_table(results_df, output_dir, "summary")


def write_validated_enhancer_summary(
    result: "ValidatedEnhancerResult",
    output_dir: Path,
) -> None:
    """Write the combined validated-enhancer tables and overall comparison plots.

    Writes ``validated_enhancers__summary``, ``validated_enhancers__per_row``,
    ``validated_enhancers__skipped`` and ``validated_enhancers__row_accounting``
    (parquet + CSV each), plus a
    per-cell-type top-1 accuracy bar chart across models at
    ``plots/accuracy_per_celltype_by_model.png``. When the per-row table spans
    more than one model, also renders an overlay ROC of all models at
    ``plots/roc_overall.png`` for direct comparison.

    Args:
        result: Combined result from :func:`run_evaluation` for a
            validated-enhancer manifest.
        output_dir: Root directory for eval artifacts.
    """
    from regrex.evaluation.plots import plot_accuracy_per_celltype_by_model, plot_roc_overall

    write_table(result.summary_table, output_dir, "validated_enhancers__summary")
    write_table(result.per_row_table, output_dir, "validated_enhancers__per_row")
    write_table(result.skipped_table, output_dir, "validated_enhancers__skipped")
    write_table(result.accounting_table, output_dir, "validated_enhancers__row_accounting")

    if not result.per_row_table.empty:
        plots_dir = output_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        plot_accuracy_per_celltype_by_model(result.per_row_table, plots_dir / "accuracy_per_celltype_by_model.png")
        if result.per_row_table["model"].nunique() > 1:
            plot_roc_overall(result.per_row_table, plots_dir / "roc_overall.png")


def log_to_wandb(
    results_df: pd.DataFrame,
    project: str | None = None,
    run_name: str | None = None,
) -> None:
    """Log evaluation metrics to W&B.

    Creates a new W&B run (or resumes) and logs each metric row as a summary value keyed as
    ``eval__{metric}__{model}__{split}``, extended with ``__{species}`` for rows carrying a head
    identity and ``__{reporting_space}`` when present, so multi-species heads and the same entry
    scored in model vs coverage space do not overwrite each other.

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
        project=project or "regrex-eval",
        name=run_name or "evaluation",
        job_type="eval",
    )

    for _, row in results_df.iterrows():
        key = f"eval__{row['metric']}__{row['model']}__{row['split']}"
        species = row.get("species")
        if species is not None and not pd.isna(species):
            key = f"{key}__{species}"
        space = row.get("reporting_space")
        if isinstance(space, str) and space:
            key = f"{key}__{space}"
        run.summary[key] = row["mean"]

    # Log full table
    table = wandb.Table(dataframe=results_df)
    run.log({"eval__results": table})

    run.finish()
    logger.info("Logged results to W&B")
