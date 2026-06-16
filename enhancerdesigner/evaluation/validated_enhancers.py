"""Validated natural enhancer evaluation mode."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from sklearn.metrics import roc_auc_score

from enhancerdesigner.data.genomic_data import GenomicData
from enhancerdesigner.evaluation.manifest import ValidatedEnhancerEntry, load_table
from enhancerdesigner.evaluation.metrics_registry import compute_metric
from enhancerdesigner.evaluation.plots import plot_validated_enhancer_results
from enhancerdesigner.evaluation.reporter import write_table
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import indices_to_onehot, seq_to_indices

logger = setup_logger(__name__)


@dataclass
class ValidatedEnhancerResult:
    """Outputs from a validated enhancer evaluation run."""

    summary_table: pd.DataFrame
    per_row_table: pd.DataFrame
    skipped_table: pd.DataFrame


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


def _safe_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute AUROC; return NaN when only one class is present."""
    if labels.size == 0 or labels.sum() == 0 or labels.sum() == labels.size:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def run_validated_enhancer_eval(
    entry: ValidatedEnhancerEntry,
    model: BaseModel,
    cfg: DictConfig,
) -> ValidatedEnhancerResult:
    """Run validated natural enhancer evaluation for one manifest entry."""
    table = load_table(entry.enhancer_table)

    if entry.species_filter is not None:
        table = table[table[entry.species_column].isin(entry.species_filter)].copy()

    skipped_rows: list[dict[str, object]] = []

    if entry.sequence_column is not None:
        sequence_series = table[entry.sequence_column]
        missing_seq_mask = sequence_series.isna() | (sequence_series.astype(str).str.strip() == "")
        if int(missing_seq_mask.sum()) > 0:
            logger.info(
                "Dropping %d rows with missing sequence in column '%s'",
                int(missing_seq_mask.sum()),
                entry.sequence_column,
            )
            for _, row in table[missing_seq_mask].iterrows():
                skipped_rows.append(
                    {
                        "enhancer_id": row[entry.enhancer_id_column],
                        "target_label": row.get(entry.target_column),
                        "drop_reason": "missing_sequence",
                    }
                )
        table = table[~missing_seq_mask].copy()
    else:
        missing_coord_mask = table[entry.coord_column].isna() | (
            table[entry.coord_column].astype(str).str.strip() == ""
        )
        if int(missing_coord_mask.sum()) > 0:
            logger.info(
                "Dropping %d rows with missing coordinate in column '%s'",
                int(missing_coord_mask.sum()),
                entry.coord_column,
            )
            for _, row in table[missing_coord_mask].iterrows():
                skipped_rows.append(
                    {
                        "enhancer_id": row[entry.enhancer_id_column],
                        "target_label": row.get(entry.target_column),
                        "drop_reason": "missing_coordinate",
                    }
                )
        table = table[~missing_coord_mask].copy()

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

    if entry.class_column is not None:
        class_series = table[entry.class_column]
        missing_class_mask = class_series.isna() | (class_series.astype(str).str.strip() == "")
        if int(missing_class_mask.sum()) > 0:
            logger.info("Dropping %d rows with missing class label", int(missing_class_mask.sum()))
            for _, row in table[missing_class_mask].iterrows():
                skipped_rows.append(
                    {
                        "enhancer_id": row[entry.enhancer_id_column],
                        "target_label": row.get(entry.target_column),
                        "drop_reason": "missing_class",
                    }
                )
        table = table[~missing_class_mask].copy()

    if table.empty:
        msg = "No rows remain after filtering missing/unmapped validated enhancer rows."
        logger.error(msg)
        raise ValueError(msg)

    track_names = _resolve_track_names(model=model, species=entry.species)
    track_to_idx = {name: idx for idx, name in enumerate(track_names)}
    label_to_track_indices: dict[str, list[int]] = {
        label: [track_to_idx[name] for name in tracks] for label, tracks in entry.target_to_track.items() if tracks
    }

    table = table.reset_index(drop=True)

    batch_scores: list[torch.Tensor] = []
    if entry.sequence_column is not None:
        expected_length = model.input_length
        sequences = table[entry.sequence_column].astype(str).tolist()
        bad_length_positions = [i for i, seq in enumerate(sequences) if len(seq) != expected_length]
        if bad_length_positions:
            logger.warning(
                "Dropping %d rows whose sequence length != model.input_length (%d)",
                len(bad_length_positions),
                expected_length,
            )
            for pos in bad_length_positions:
                row = table.iloc[pos]
                skipped_rows.append(
                    {
                        "enhancer_id": row[entry.enhancer_id_column],
                        "target_label": row.get(entry.target_column),
                        "drop_reason": "length_mismatch",
                    }
                )
            keep_mask = np.ones(len(table), dtype=bool)
            keep_mask[bad_length_positions] = False
            table = table.iloc[keep_mask].reset_index(drop=True)
            sequences = [seq for seq, keep in zip(sequences, keep_mask, strict=True) if keep]

        if not sequences:
            msg = "No sequences remain after length validation."
            logger.error(msg)
            raise ValueError(msg)

        indices = np.stack([seq_to_indices(seq) for seq in sequences], axis=0).astype(np.int64)
        indices_tensor = torch.from_numpy(indices)
        with torch.no_grad():
            for start in range(0, indices_tensor.shape[0], entry.batch_size):
                batch_indices = indices_tensor[start : start + entry.batch_size]
                batch_onehot = indices_to_onehot(batch_indices)
                output = model.forward_onehot(batch_onehot, species=entry.species)
                if output.ndim != 3:
                    msg = f"Expected forward_onehot output shape (B, output_bins, num_tracks), got {tuple(output.shape)}"
                    logger.error(msg)
                    raise ValueError(msg)
                batch_scores.append(output.mean(dim=1).cpu())
    else:
        multi_assembly = not (len(entry.fasta) == 1 and "_default" in entry.fasta)
        assembly_column = entry.species_column if multi_assembly else None
        genomic_data = GenomicData.from_model(
            regions=table,
            genome_path=dict(entry.fasta),
            model=model,
            coord_column=entry.coord_column,
            assembly_column=assembly_column,
        )

        fetched_positions = genomic_data.metadata_df.index.tolist()
        dropped_positions = sorted(set(range(len(table))) - set(fetched_positions))
        for pos in dropped_positions:
            row = table.iloc[pos]
            skipped_rows.append(
                {
                    "enhancer_id": row[entry.enhancer_id_column],
                    "target_label": row.get(entry.target_column),
                    "drop_reason": "fetch_failed",
                }
            )
        if dropped_positions:
            logger.warning(
                "GenomicData could not fetch %d rows (bad coordinates, missing chromosome, or region > input_length)",
                len(dropped_positions),
            )

        table = table.iloc[fetched_positions].reset_index(drop=True)

        with torch.no_grad():
            for _start, _end, batch in genomic_data.iter_onehot_batches(batch_size=entry.batch_size):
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
    track_name_to_label = {
        track_names[idx]: label for label, indices in label_to_track_indices.items() for idx in indices
    }
    predicted_top1_track_names = [track_names[idx] for idx in pred_top1.tolist()]
    per_row_data: dict[str, object] = {
        "model": model_name,
        "enhancer_id": table[entry.enhancer_id_column].tolist(),
        "target_label": table[entry.target_column].astype(str).tolist(),
        "target_tracks": [[track_names[idx] for idx in indices] for indices in target_tracks_per_row],
        "target_track_indices": target_tracks_per_row,
        "predicted_top1_track": predicted_top1_track_names,
        "predicted_top1_target_label": [track_name_to_label.get(name, name) for name in predicted_top1_track_names],
        "best_target_score": target_scores.tolist(),
        "target_rank": target_rank.tolist(),
        "target_rank_normalized": target_rank_normalized.tolist(),
        "specificity_ratio": specificity_ratio.tolist(),
        "top1_top2_gap": top1_top2_gap.tolist(),
    }
    if entry.class_column is not None:
        class_values = table[entry.class_column].astype(str).tolist()
        prefixes = tuple(entry.positive_class_prefixes)
        is_positive = [value.startswith(prefixes) for value in class_values]
        per_row_data["enhancer_class"] = class_values
        per_row_data["is_positive"] = is_positive

    per_row_df = pd.DataFrame(per_row_data)
    write_table(per_row_df, output_dir, "validated_enhancers__per_row")

    if entry.class_column is not None:
        labels_arr = np.asarray(per_row_data["is_positive"], dtype=bool)
        scores_arr = np.asarray(per_row_data["best_target_score"], dtype=float)
        summary["validated_enhancer_auroc"] = _safe_auroc(scores_arr, labels_arr)
        per_class_aurocs: list[tuple[str, float, int, int]] = []
        for label in sorted(set(per_row_data["target_label"])):
            mask = np.array([row_label == label for row_label in per_row_data["target_label"]])
            class_auroc = _safe_auroc(scores_arr[mask], labels_arr[mask])
            per_class_aurocs.append((label, class_auroc, int(labels_arr[mask].sum()), int(mask.sum())))
        valid = [auroc for _, auroc, _, _ in per_class_aurocs if not np.isnan(auroc)]
        summary["validated_enhancer_auroc_per_celltype_mean"] = float(np.mean(valid)) if valid else float("nan")
        logger.info(
            "AUROC overall=%.3f; per-cell-type computed for %d/%d classes",
            summary["validated_enhancer_auroc"],
            len(valid),
            len(per_class_aurocs),
        )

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
    )
