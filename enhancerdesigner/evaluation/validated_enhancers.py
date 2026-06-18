"""Validated natural enhancer evaluation mode."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from enhancerdesigner.data.genomic_data import GenomicData
from enhancerdesigner.data.sequence_data import SequenceData
from enhancerdesigner.evaluation.manifest import (
    ValidatedEnhancerEntry,
    load_table,
    validate_validated_enhancer_entry,
)
from enhancerdesigner.evaluation.metrics_registry import compute_metric
from enhancerdesigner.evaluation.plots import plot_validated_enhancer_results
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import validate_dna_sequence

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


def model_output_subdir(model_ref: str) -> str:
    """Filesystem-safe subdirectory name for a model reference.

    For path-like references (anything containing a ``/``) only the basename
    is used and any ``.ckpt`` suffix is stripped, so
    ``"/data/model-zoo/M1/foo.ckpt"`` becomes ``"foo"``. Registry names like
    ``"BG-human-enformer"`` are kept as-is. Any remaining non-alphanumeric
    characters are collapsed to ``_``.
    """
    if "/" in model_ref:
        path = Path(model_ref)
        name = path.stem if path.suffix == ".ckpt" else path.name
    else:
        name = model_ref
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def _safe_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute AUROC; return NaN when only one class is present."""
    if labels.size == 0 or labels.sum() == 0 or labels.sum() == labels.size:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def _record_skip(
    rows: pd.DataFrame,
    *,
    enhancer_id_column: str,
    target_column: str,
    drop_reason: str,
    skipped: list[dict[str, object]],
) -> None:
    """Append a ``drop_reason`` skip record for each row in ``rows``."""
    for _, row in rows.iterrows():
        skipped.append(
            {
                "enhancer_id": row[enhancer_id_column],
                "target_label": row.get(target_column),
                "drop_reason": drop_reason,
            }
        )


def _drop_blank_rows(
    table: pd.DataFrame,
    column: str,
    *,
    noun: str,
    drop_reason: str,
    enhancer_id_column: str,
    target_column: str,
    skipped: list[dict[str, object]],
) -> pd.DataFrame:
    """Drop rows where ``column`` is null or whitespace-only, recording skips.

    Logs ``"Dropping <N> rows with missing <noun> in column '<column>'"`` and
    appends one skip record per dropped row with ``drop_reason``.
    """
    series = table[column]
    mask = series.isna() | (series.astype(str).str.strip() == "")
    n_dropped = int(mask.sum())
    if n_dropped > 0:
        logger.info("Dropping %d rows with missing %s in column '%s'", n_dropped, noun, column)
        _record_skip(
            rows=table[mask],
            enhancer_id_column=enhancer_id_column,
            target_column=target_column,
            drop_reason=drop_reason,
            skipped=skipped,
        )
    return table[~mask].copy()


def _filter_input_table(
    entry: ValidatedEnhancerEntry,
    skipped: list[dict[str, object]],
) -> pd.DataFrame:
    """Load and pre-filter the enhancer table, recording dropped rows.

    Applies, in order:
      1. Optional species filter (``entry.species_filter``).
      2. Missing-target filter on ``entry.target_column`` (null/blank labels).
      3. Missing-sequence filter when ``entry.sequence_column`` is set, else
         a missing-coordinate filter on ``entry.coord_column``.
      4. Unmapped-target-label filter (labels mapped to ``None``/``[]``).
      5. Missing-class filter when ``entry.class_column`` is set.
    """
    table = load_table(entry.enhancer_table)

    if entry.species_filter is not None:
        table = table[table[entry.species_column].isin(entry.species_filter)].copy()

    table = _drop_blank_rows(
        table,
        entry.target_column,
        noun="target label",
        drop_reason="missing_target",
        enhancer_id_column=entry.enhancer_id_column,
        target_column=entry.target_column,
        skipped=skipped,
    )

    if entry.sequence_column is not None:
        table = _drop_blank_rows(
            table,
            entry.sequence_column,
            noun="sequence",
            drop_reason="missing_sequence",
            enhancer_id_column=entry.enhancer_id_column,
            target_column=entry.target_column,
            skipped=skipped,
        )
    else:
        table = _drop_blank_rows(
            table,
            entry.coord_column,
            noun="coordinate",
            drop_reason="missing_coordinate",
            enhancer_id_column=entry.enhancer_id_column,
            target_column=entry.target_column,
            skipped=skipped,
        )

    skip_labels = {label for label, tracks in entry.target_to_track.items() if not tracks}
    unmapped_mask = table[entry.target_column].astype(str).isin(skip_labels)
    n_unmapped = int(unmapped_mask.sum())
    if n_unmapped > 0:
        logger.info("Dropping %d rows whose target label maps to no tracks", n_unmapped)
        _record_skip(
            rows=table[unmapped_mask],
            enhancer_id_column=entry.enhancer_id_column,
            target_column=entry.target_column,
            drop_reason="unmapped_target",
            skipped=skipped,
        )
    table = table[~unmapped_mask].copy()

    if entry.class_column is not None:
        table = _drop_blank_rows(
            table,
            entry.class_column,
            noun="class label",
            drop_reason="missing_class",
            enhancer_id_column=entry.enhancer_id_column,
            target_column=entry.target_column,
            skipped=skipped,
        )

    return table


def _build_label_to_track_indices(
    target_to_track: dict[str, list[str] | None],
    track_names: list[str],
) -> dict[str, list[int]]:
    """Map each non-empty label in ``target_to_track`` to model track indices.

    Track names absent from ``track_names`` are skipped (a model may lack some
    mapped tracks when ``restrict_to_shared_targets`` relaxes validation); a
    label whose tracks are all absent maps to an empty list.
    """
    track_to_idx = {name: idx for idx, name in enumerate(track_names)}
    return {
        label: [track_to_idx[name] for name in tracks if name in track_to_idx]
        for label, tracks in target_to_track.items()
        if tracks
    }


def _validate_forward_output(output: torch.Tensor) -> None:
    """Raise ``ValueError`` if ``output`` is not a 3-D ``(B, output_bins, num_tracks)`` tensor."""
    if output.ndim != 3:
        msg = f"Expected forward_onehot output shape (B, output_bins, num_tracks), got {tuple(output.shape)}"
        logger.error(msg)
        raise ValueError(msg)


def _score_from_sequence_column(
    table: pd.DataFrame,
    entry: ValidatedEnhancerEntry,
    model: BaseModel,
    skipped: list[dict[str, object]],
) -> tuple[torch.Tensor, pd.DataFrame]:
    """Encode sequences from ``entry.sequence_column`` via :class:`SequenceData` and score.

    Sequences are centre-cropped/padded to ``model.input_length`` (consistent with
    the FASTA path and the inference/interpretation code), so length differences no
    longer drop rows. Rows whose value is not a valid DNA string are recorded as
    ``invalid_sequence`` skips rather than aborting the run.

    Returns a score tensor of shape ``(n_kept, num_tracks)`` plus the
    correspondingly filtered table.

    Raises:
        ValueError: If no valid sequences remain.
    """
    sequences = table[entry.sequence_column].astype(str).tolist()
    bad_positions = [i for i, seq in enumerate(sequences) if not validate_dna_sequence(seq, allow_n=True)]
    if bad_positions:
        logger.warning(
            "Dropping %d rows with invalid DNA in sequence_column '%s'",
            len(bad_positions),
            entry.sequence_column,
        )
        _record_skip(
            rows=table.iloc[bad_positions],
            enhancer_id_column=entry.enhancer_id_column,
            target_column=entry.target_column,
            drop_reason="invalid_sequence",
            skipped=skipped,
        )
        keep_mask = np.ones(len(table), dtype=bool)
        keep_mask[bad_positions] = False
        table = table.iloc[keep_mask].reset_index(drop=True)
        sequences = [seq for seq, keep in zip(sequences, keep_mask, strict=True) if keep]

    if not sequences:
        msg = "No valid sequences remain in sequence_column."
        logger.error(msg)
        raise ValueError(msg)

    sequence_data = SequenceData.from_model(sequences, model=model)
    batch_scores: list[torch.Tensor] = []
    with torch.no_grad():
        for _start, _end, batch in sequence_data.iter_onehot_batches(batch_size=entry.batch_size):
            output = model.forward_onehot(batch, species=entry.species)
            _validate_forward_output(output)
            batch_scores.append(output.mean(dim=1).cpu())

    return torch.cat(batch_scores, dim=0), table


def _score_from_fasta(
    table: pd.DataFrame,
    entry: ValidatedEnhancerEntry,
    model: BaseModel,
    skipped: list[dict[str, object]],
) -> tuple[torch.Tensor, pd.DataFrame]:
    """Fetch sequences from FASTA via ``GenomicData`` and run ``model.forward_onehot``.

    Rows whose region cannot be fetched (bad coordinate, missing chromosome,
    region wider than ``model.input_length``) are recorded as ``fetch_failed``
    and removed from the returned table.
    """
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
    if dropped_positions:
        logger.warning(
            "GenomicData could not fetch %d rows (bad coordinates, missing chromosome, or region > input_length)",
            len(dropped_positions),
        )
        _record_skip(
            rows=table.iloc[dropped_positions],
            enhancer_id_column=entry.enhancer_id_column,
            target_column=entry.target_column,
            drop_reason="fetch_failed",
            skipped=skipped,
        )

    table = table.iloc[fetched_positions].reset_index(drop=True)

    batch_scores: list[torch.Tensor] = []
    with torch.no_grad():
        for _start, _end, batch in genomic_data.iter_onehot_batches(batch_size=entry.batch_size):
            output = model.forward_onehot(batch, species=entry.species)
            _validate_forward_output(output)
            batch_scores.append(output.mean(dim=1).cpu())

    return torch.cat(batch_scores, dim=0), table


def _build_target_mask(
    labels: list[str],
    label_to_track_indices: dict[str, list[int]],
    n_tracks: int,
) -> torch.Tensor:
    """Build a ``(n_rows, n_tracks)`` boolean mask: True at each row's target tracks."""
    mask = torch.zeros((len(labels), n_tracks), dtype=torch.bool)
    for row_idx, label in enumerate(labels):
        for col_idx in label_to_track_indices[label]:
            mask[row_idx, col_idx] = True
    return mask


@dataclass
class _PerRowMetrics:
    """Per-row tensors derived from ``scores`` and ``target_mask``.

    All tensors are 1-D with shape ``(n_rows,)``.
    """

    pred_top1: torch.Tensor
    target_scores: torch.Tensor
    target_rank: torch.Tensor
    target_rank_normalized: torch.Tensor
    specificity_ratio: torch.Tensor
    top1_top2_gap: torch.Tensor


def _compute_per_row_metrics(scores: torch.Tensor, target_mask: torch.Tensor) -> _PerRowMetrics:
    """Compute per-row argmax, target score, rank (raw + normalized), specificity, and top1-top2 gap.

    For single-track models, ``target_rank_normalized`` and ``specificity_ratio``
    collapse to 1.0 and ``top1_top2_gap`` to 0.0 since the comparison is
    undefined.
    """
    n_rows, n_tracks = scores.shape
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

    return _PerRowMetrics(
        pred_top1=pred_top1,
        target_scores=target_scores,
        target_rank=target_rank,
        target_rank_normalized=target_rank_normalized,
        specificity_ratio=specificity_ratio,
        top1_top2_gap=top1_top2_gap,
    )


def _build_per_row_table(
    *,
    table: pd.DataFrame,
    entry: ValidatedEnhancerEntry,
    model_name: str,
    track_names: list[str],
    label_to_track_indices: dict[str, list[int]],
    per_row_metrics: _PerRowMetrics,
) -> pd.DataFrame:
    """Assemble the per-row results DataFrame, including class columns when configured."""
    target_tracks_per_row = [list(label_to_track_indices[label]) for label in table[entry.target_column].astype(str)]
    # Resolve each model track to its most specific label (fewest tracks) so a
    # predicted fine track is reported under its fine label rather than absorbed by
    # an umbrella label that also lists it (e.g. a predicted Lamp5 track maps to
    # "Lamp5", not "Neuron"). Ties break alphabetically for determinism.
    track_to_labels: dict[str, list[str]] = {}
    for label, indices in label_to_track_indices.items():
        for idx in indices:
            track_to_labels.setdefault(track_names[idx], []).append(label)
    track_name_to_label = {
        track: min(labels, key=lambda lbl: (len(label_to_track_indices[lbl]), lbl))
        for track, labels in track_to_labels.items()
    }
    predicted_top1_track_names = [track_names[idx] for idx in per_row_metrics.pred_top1.tolist()]
    per_row_data: dict[str, object] = {
        "model": model_name,
        "enhancer_id": table[entry.enhancer_id_column].tolist(),
        "target_label": table[entry.target_column].astype(str).tolist(),
        "target_tracks": [[track_names[idx] for idx in indices] for indices in target_tracks_per_row],
        "target_track_indices": target_tracks_per_row,
        "predicted_top1_track": predicted_top1_track_names,
        "predicted_top1_target_label": [track_name_to_label.get(name, name) for name in predicted_top1_track_names],
        "best_target_score": per_row_metrics.target_scores.tolist(),
        "target_rank": per_row_metrics.target_rank.tolist(),
        "target_rank_normalized": per_row_metrics.target_rank_normalized.tolist(),
        "specificity_ratio": per_row_metrics.specificity_ratio.tolist(),
        "top1_top2_gap": per_row_metrics.top1_top2_gap.tolist(),
    }
    if entry.class_column is not None:
        class_values = table[entry.class_column].astype(str).tolist()
        prefixes = tuple(entry.positive_class_prefixes)
        per_row_data["enhancer_class"] = class_values
        per_row_data["is_positive"] = [value.startswith(prefixes) for value in class_values]
    return pd.DataFrame(per_row_data)


def _compute_auroc_summary(per_row_df: pd.DataFrame, summary: dict[str, float]) -> None:
    """Append overall and per-cell-type AUROC entries to ``summary`` (mutates in place).

    Requires ``per_row_df`` to contain ``is_positive``, ``best_target_score``,
    and ``target_label`` columns. Single-class per-cell-type AUROCs are NaN
    and excluded from the per-cell-type mean.
    """
    labels_arr = per_row_df["is_positive"].to_numpy(dtype=bool)
    scores_arr = per_row_df["best_target_score"].to_numpy(dtype=float)
    target_labels = per_row_df["target_label"].tolist()

    summary["validated_enhancer_auroc"] = _safe_auroc(scores_arr, labels_arr)

    per_class: list[tuple[str, float, int, int]] = []
    for label in sorted(set(target_labels)):
        mask = np.array([row_label == label for row_label in target_labels])
        per_class.append(
            (
                label,
                _safe_auroc(scores_arr[mask], labels_arr[mask]),
                int(labels_arr[mask].sum()),
                int(mask.sum()),
            )
        )
    valid = [auroc for _, auroc, _, _ in per_class if not np.isnan(auroc)]
    summary["validated_enhancer_auroc_per_celltype_mean"] = float(np.mean(valid)) if valid else float("nan")
    logger.info(
        "AUROC overall=%.3f; per-cell-type computed for %d/%d classes",
        summary["validated_enhancer_auroc"],
        len(valid),
        len(per_class),
    )


@dataclass
class _ScoredEntry:
    """Scored output for one validated-enhancer entry, before metric finalization.

    Carries everything needed to compute metrics without re-loading the model,
    so the evaluator can score all entries, derive a cross-model shared-target
    set, and then finalize each entry against it.
    """

    entry: ValidatedEnhancerEntry
    table: pd.DataFrame
    scores: torch.Tensor  # (n_rows, n_tracks)
    track_names: list[str]
    skipped_rows: list[dict[str, object]]


def supported_labels(entry: ValidatedEnhancerEntry, track_names: list[str]) -> set[str]:
    """Return the target labels a model with ``track_names`` can predict.

    A label is supported when at least one of its mapped tracks is in
    ``track_names``; labels mapped to ``None``/``[]`` are unsupported.
    """
    names = set(track_names)
    return {
        label for label, tracks in entry.target_to_track.items() if tracks and any(track in names for track in tracks)
    }


def score_validated_enhancer_entry(entry: ValidatedEnhancerEntry, model: BaseModel) -> _ScoredEntry:
    """Pre-filter the enhancer table and score every sequence (no metrics yet).

    Split out from metric finalization so the evaluator can compute a shared
    target set across models before ranking (see
    :func:`finalize_validated_enhancer_entry`).
    """
    skipped_rows: list[dict[str, object]] = []

    table = _filter_input_table(entry=entry, skipped=skipped_rows)
    if table.empty:
        msg = "No rows remain after filtering missing/unmapped validated enhancer rows."
        logger.error(msg)
        raise ValueError(msg)

    track_names = _resolve_track_names(model=model, species=entry.species)
    table = table.reset_index(drop=True)
    if entry.sequence_column is not None:
        scores, table = _score_from_sequence_column(table=table, entry=entry, model=model, skipped=skipped_rows)
    else:
        scores, table = _score_from_fasta(table=table, entry=entry, model=model, skipped=skipped_rows)

    return _ScoredEntry(entry=entry, table=table, scores=scores, track_names=track_names, skipped_rows=skipped_rows)


def _restrict_to_shared(scored: _ScoredEntry, shared_labels: set[str]) -> tuple[pd.DataFrame, torch.Tensor, list[str]]:
    """Restrict rows and the ranking candidate set to ``shared_labels``.

    Drops rows whose target label is not shared (recorded as
    ``not_shared_target``) and keeps only the score columns for the shared
    labels' tracks, returning ``(table, scores, candidate_track_names)`` in the
    restricted candidate-track space.
    """
    entry = scored.entry
    keep = scored.table[entry.target_column].astype(str).isin(shared_labels).to_numpy()
    dropped = scored.table[~keep]
    if len(dropped) > 0:
        logger.info("Restricting to shared targets: dropping %d rows outside the shared set", len(dropped))
        _record_skip(
            rows=dropped,
            enhancer_id_column=entry.enhancer_id_column,
            target_column=entry.target_column,
            drop_reason="not_shared_target",
            skipped=scored.skipped_rows,
        )
    table = scored.table[keep].reset_index(drop=True)
    scores = scored.scores[keep]

    name_to_idx = {name: idx for idx, name in enumerate(scored.track_names)}
    candidate_names: list[str] = []
    seen: set[str] = set()
    for label in sorted(shared_labels):
        for track in entry.target_to_track.get(label, []):
            if track in name_to_idx and track not in seen:
                seen.add(track)
                candidate_names.append(track)
    candidate_cols = [name_to_idx[name] for name in candidate_names]
    return table, scores[:, candidate_cols], candidate_names


def finalize_validated_enhancer_entry(
    scored: _ScoredEntry,
    output_dir: Path,
    shared_labels: set[str] | None = None,
) -> ValidatedEnhancerResult:
    """Compute metrics, the per-row table, and plots from a scored entry.

    When ``shared_labels`` is given, both the scored rows and the ranking
    candidate set are restricted to those labels, so top-1 / rank / specificity
    are comparable across models with different track vocabularies. When it is
    ``None`` the model's full track set is used (default single-model behaviour).
    """
    entry = scored.entry
    skipped_rows = scored.skipped_rows

    if shared_labels is not None:
        table, scores, track_names = _restrict_to_shared(scored, shared_labels)
    else:
        table, scores, track_names = scored.table, scored.scores, scored.track_names

    if table.empty:
        msg = "No rows remain after restricting to shared target labels."
        logger.error(msg)
        raise ValueError(msg)

    label_to_track_indices = _build_label_to_track_indices(
        target_to_track=entry.target_to_track,
        track_names=track_names,
    )
    n_tracks = scores.shape[1]
    target_mask = _build_target_mask(
        labels=table[entry.target_column].astype(str).tolist(),
        label_to_track_indices=label_to_track_indices,
        n_tracks=n_tracks,
    )

    summary: dict[str, float] = {}
    for metric_name in entry.metrics:
        summary.update(compute_metric(metric_name=metric_name, scores=scores, target_mask=target_mask, topk=entry.topk))

    per_row_metrics = _compute_per_row_metrics(scores=scores, target_mask=target_mask)

    model_name = entry.name
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots" / model_output_subdir(model_name)

    per_row_df = _build_per_row_table(
        table=table,
        entry=entry,
        model_name=model_name,
        track_names=track_names,
        label_to_track_indices=label_to_track_indices,
        per_row_metrics=per_row_metrics,
    )

    if entry.class_column is not None:
        _compute_auroc_summary(per_row_df=per_row_df, summary=summary)

    skipped_df = pd.DataFrame(skipped_rows, columns=["enhancer_id", "target_label", "drop_reason"])
    skipped_df.insert(0, "model", model_name)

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

    plot_validated_enhancer_results(per_row=per_row_df, output_dir=plots_dir)

    return ValidatedEnhancerResult(
        summary_table=summary_df,
        per_row_table=per_row_df,
        skipped_table=skipped_df,
    )


def run_validated_enhancer_eval(
    entry: ValidatedEnhancerEntry,
    model: BaseModel,
    output_dir: Path,
) -> ValidatedEnhancerResult:
    """Run validated natural enhancer evaluation for one manifest entry.

    Convenience wrapper that validates the entry against ``model``, scores it
    (:func:`score_validated_enhancer_entry`), and finalizes it
    (:func:`finalize_validated_enhancer_entry`). Validating up front surfaces
    manifest/model mismatches as clear errors instead of later
    ``KeyError``/mask failures. When ``entry.restrict_to_shared_targets`` is set,
    the model's supported labels are used as the shared set so the single-model
    path matches the evaluator's cross-model behaviour; otherwise the full track
    set is used. (For multiple models the evaluator intersects supported labels
    across models before finalizing.)

    The summary, per-row, and skipped DataFrames all carry a ``model`` column
    but are **not** written to disk here; the caller concatenates them across
    models and writes the combined tables at the top level of ``output_dir``.

    Args:
        entry: Manifest entry describing the table, target mapping, and metrics.
        model: Loaded ``BaseModel`` whose ``forward_onehot`` produces predictions.
        output_dir: Root of the eval output; per-model plots are written under
            ``output_dir/plots/<model_slug>/``.

    Returns:
        ``ValidatedEnhancerResult`` with the summary, per-row, and skipped tables.
    """
    validate_validated_enhancer_entry(entry=entry, model=model)
    scored = score_validated_enhancer_entry(entry=entry, model=model)
    shared_labels = supported_labels(entry, scored.track_names) if entry.restrict_to_shared_targets else None
    return finalize_validated_enhancer_entry(scored=scored, output_dir=output_dir, shared_labels=shared_labels)
