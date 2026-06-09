"""Validated natural enhancer evaluation mode."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig

from enhancerdesigner.data.sequence_data import SequenceData
from enhancerdesigner.evaluation.manifest import ValidatedEnhancerEntry, load_table
from enhancerdesigner.evaluation.metrics_registry import compute_metric
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class ValidatedEnhancerResult:
    """Outputs from a validated enhancer evaluation run."""

    summary_table: pd.DataFrame
    per_row_table: pd.DataFrame
    skipped_table: pd.DataFrame
    cropped_count: int
    max_original_length: int


def _resolve_track_names(model: BaseModel, species: str | None) -> list[str]:
    target_names = model.target_names
    if isinstance(target_names, dict):
        if species is None:
            msg = "entry.species is required for multi-species models in validated enhancer evaluation."
            logger.error(msg)
            raise ValueError(msg)
        return target_names[species]
    return target_names


def _resolve_output_dir(cfg: DictConfig) -> Path:
    output_dir = cfg.get("output_dir")
    path = Path(str(output_dir)) if output_dir is not None else Path.cwd()
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_validated_enhancer_eval(
    entry: ValidatedEnhancerEntry,
    model: BaseModel,
    cfg: DictConfig,
) -> ValidatedEnhancerResult:
    """Run validated natural enhancer evaluation for one manifest entry."""
    table = load_table(entry.enhancer_table)

    if entry.species_filter is not None:
        table = table[table["Species"].isin(entry.species_filter)].copy()

    skipped_rows: list[dict[str, object]] = []

    sequence_series = table[entry.sequence_column]
    empty_sequence_mask = sequence_series.fillna("").astype(str).str.strip() == ""
    missing_sequence_mask = sequence_series.isna() | empty_sequence_mask
    if int(missing_sequence_mask.sum()) > 0:
        logger.info(
            "Dropping %d rows with missing sequence in column '%s'",
            int(missing_sequence_mask.sum()),
            entry.sequence_column,
        )
        for _, row in table[missing_sequence_mask].iterrows():
            skipped_rows.append(
                {
                    "enhancer_id": row[entry.enhancer_id_column],
                    "target_label": row.get(entry.target_column),
                    "drop_reason": "missing_sequence",
                }
            )
    table = table[~missing_sequence_mask].copy()

    unmapped_mask = table[entry.target_column].map(entry.target_to_track).isna()
    if int(unmapped_mask.sum()) > 0:
        logger.info("Dropping %d rows whose target label maps to null", int(unmapped_mask.sum()))
        for _, row in table[unmapped_mask].iterrows():
            skipped_rows.append(
                {
                    "enhancer_id": row[entry.enhancer_id_column],
                    "target_label": row.get(entry.target_column),
                    "drop_reason": "unmapped_target",
                }
            )
    table = table[~unmapped_mask].copy()

    if table.empty:
        msg = "No rows remain after filtering missing/unmapped validated enhancer rows."
        logger.error(msg)
        raise ValueError(msg)

    track_names = _resolve_track_names(model=model, species=entry.species)
    track_to_idx = {name: idx for idx, name in enumerate(track_names)}
    label_to_track_idx = {
        label: track_to_idx[track_name] for label, track_name in entry.target_to_track.items() if track_name is not None
    }

    sequences = table[entry.sequence_column].astype(str).tolist()
    sequence_data = SequenceData.from_model(sequences=sequences, model=model, metadata_df=table.reset_index(drop=True))

    original_lengths = sequence_data.original_lengths
    cropped_lengths = [length for length in original_lengths if length > model.input_length]
    cropped_count = len(cropped_lengths)
    max_original_length = max(original_lengths)
    if cropped_count > 0:
        logger.info(
            "Center-cropped %d rows longer than input_length=%d (max original length=%d)",
            cropped_count,
            model.input_length,
            max_original_length,
        )

    batch_scores: list[torch.Tensor] = []
    with torch.no_grad():
        for _start, _end, batch in sequence_data.iter_onehot_batches(batch_size=entry.batch_size):
            output = model.forward_onehot(batch, species=entry.species)
            if output.ndim != 3:
                msg = f"Expected forward_onehot output shape (B, output_bins, num_tracks), got {tuple(output.shape)}"
                logger.error(msg)
                raise ValueError(msg)
            batch_scores.append(output.mean(dim=1).cpu())

    scores = torch.cat(batch_scores, dim=0)
    target_idx = torch.tensor(
        [label_to_track_idx[str(label)] for label in table[entry.target_column]], dtype=torch.long
    )

    summary: dict[str, float] = {}
    for metric_name in entry.metrics:
        summary.update(compute_metric(metric_name=metric_name, scores=scores, target_idx=target_idx, topk=entry.topk))

    pred_top1 = scores.argmax(dim=1)
    target_scores = scores[torch.arange(scores.shape[0]), target_idx]
    better_count = (scores > target_scores.unsqueeze(1)).sum(dim=1)
    target_rank = better_count + 1
    if scores.shape[1] == 1:
        target_rank_normalized = torch.ones(scores.shape[0], dtype=torch.float32)
        specificity_ratio = torch.ones(scores.shape[0], dtype=torch.float32)
    else:
        target_rank_normalized = 1.0 - (target_rank.float() - 1.0) / float(scores.shape[1] - 1)
        non_target_mean = (scores.sum(dim=1) - target_scores) / float(scores.shape[1] - 1)
        non_target_mean = torch.clamp(non_target_mean, min=1e-6)
        specificity_ratio = target_scores / non_target_mean

    model_name = entry.model
    output_dir = _resolve_output_dir(cfg=cfg)
    per_row_df = pd.DataFrame(
        {
            "model": model_name,
            "enhancer_id": table[entry.enhancer_id_column].tolist(),
            "target_label": table[entry.target_column].astype(str).tolist(),
            "target_track": [entry.target_to_track[str(label)] for label in table[entry.target_column]],
            "target_idx": target_idx.tolist(),
            "predicted_top1_track": [track_names[idx] for idx in pred_top1.tolist()],
            "target_score": target_scores.tolist(),
            "target_rank": target_rank.tolist(),
            "target_rank_normalized": target_rank_normalized.tolist(),
            "specificity_ratio": specificity_ratio.tolist(),
        }
    )
    per_row_df.to_parquet(output_dir / "validated_enhancers__per_row.parquet", index=False)

    skipped_df = pd.DataFrame(skipped_rows, columns=["enhancer_id", "target_label", "drop_reason"])
    skipped_df.to_parquet(output_dir / "validated_enhancers__skipped.parquet", index=False)

    summary_df = pd.DataFrame(
        [
            {
                "model": model_name,
                "entry_type": entry.entry_type,
                "metric": metric_name,
                "value": metric_value,
            }
            for metric_name, metric_value in summary.items()
        ]
    )
    summary_df.to_parquet(output_dir / "validated_enhancers__summary.parquet", index=False)

    return ValidatedEnhancerResult(
        summary_table=summary_df,
        per_row_table=per_row_df,
        skipped_table=skipped_df,
        cropped_count=cropped_count,
        max_original_length=max_original_length,
    )
