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
from enhancerdesigner.evaluation.plots import plot_validated_enhancer_results
from enhancerdesigner.evaluation.reporter import write_table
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
    missing_sequence_mask = sequence_series.fillna("").astype(str).str.strip() == ""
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

    skip_labels = {label for label, tracks in entry.target_to_track.items() if not tracks}
    unmapped_mask = table[entry.target_column].astype(str).isin(skip_labels)
    if int(unmapped_mask.sum()) > 0:
        logger.info("Dropping %d rows whose target label maps to no tracks", int(unmapped_mask.sum()))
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
    label_to_track_indices: dict[str, list[int]] = {
        label: [track_to_idx[name] for name in tracks] for label, tracks in entry.target_to_track.items() if tracks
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
    n_rows, n_tracks = scores.shape
    target_mask = torch.zeros((n_rows, n_tracks), dtype=torch.bool)
    for row_idx, label in enumerate(table[entry.target_column].astype(str).tolist()):
        for col_idx in label_to_track_indices[label]:
            target_mask[row_idx, col_idx] = True

    summary: dict[str, float] = {}
    for metric_name in entry.metrics:
        summary.update(compute_metric(metric_name=metric_name, scores=scores, target_mask=target_mask, topk=entry.topk))

    pred_top1 = scores.argmax(dim=1)
    masked_for_target = scores.masked_fill(~target_mask, float("-inf"))
    target_scores = masked_for_target.max(dim=1).values
    better_count = (scores > target_scores.unsqueeze(1)).sum(dim=1)
    target_rank = better_count + 1
    if n_tracks == 1:
        target_rank_normalized = torch.ones(n_rows, dtype=torch.float32)
        specificity_ratio = torch.ones(n_rows, dtype=torch.float32)
        top1_top2_gap = torch.zeros(n_rows, dtype=torch.float32)
    else:
        target_rank_normalized = 1.0 - (target_rank.float() - 1.0) / float(n_tracks - 1)
        non_target_count = (~target_mask).sum(dim=1).float().clamp(min=1.0)
        non_target_mean = scores.masked_fill(target_mask, 0.0).sum(dim=1) / non_target_count
        non_target_mean = torch.clamp(non_target_mean, min=1e-6)
        specificity_ratio = target_scores / non_target_mean
        top2_values = torch.topk(scores, k=2, dim=1).values
        top1_top2_gap = top2_values[:, 0] - top2_values[:, 1]

    model_name = entry.model
    output_dir = _resolve_output_dir(cfg=cfg)
    target_tracks_per_row = [list(label_to_track_indices[label]) for label in table[entry.target_column].astype(str)]
    per_row_df = pd.DataFrame(
        {
            "model": model_name,
            "enhancer_id": table[entry.enhancer_id_column].tolist(),
            "target_label": table[entry.target_column].astype(str).tolist(),
            "target_tracks": [[track_names[idx] for idx in indices] for indices in target_tracks_per_row],
            "target_track_indices": target_tracks_per_row,
            "predicted_top1_track": [track_names[idx] for idx in pred_top1.tolist()],
            "best_target_score": target_scores.tolist(),
            "target_rank": target_rank.tolist(),
            "target_rank_normalized": target_rank_normalized.tolist(),
            "specificity_ratio": specificity_ratio.tolist(),
            "top1_top2_gap": top1_top2_gap.tolist(),
        }
    )
    write_table(per_row_df, output_dir, "validated_enhancers__per_row")

    skipped_df = pd.DataFrame(skipped_rows, columns=["enhancer_id", "target_label", "drop_reason"])
    write_table(skipped_df, output_dir, "validated_enhancers__skipped")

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
    write_table(summary_df, output_dir, "validated_enhancers__summary")

    plot_validated_enhancer_results(per_row=per_row_df, output_dir=output_dir / "plots")

    return ValidatedEnhancerResult(
        summary_table=summary_df,
        per_row_table=per_row_df,
        skipped_table=skipped_df,
        cropped_count=cropped_count,
        max_original_length=max_original_length,
    )
