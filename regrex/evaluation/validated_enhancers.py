"""Validated natural enhancer evaluation mode."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from regrex.data.inputs.genomic_data import GenomicData, GenomicRegionError
from regrex.data.inputs.sequence_data import SequenceData
from regrex.data.preparation.bigwig_signal import BigWigSignalReader
from regrex.evaluation.manifest import (
    ValidatedEnhancerEntry,
    load_table,
    validate_validated_enhancer_entry,
)
from regrex.evaluation.metrics_registry import (
    ValidatedEnhancerPerRow,
    compute_validated_enhancer_metric,
    compute_validated_enhancer_per_row,
)
from regrex.evaluation.plots import plot_validated_enhancer_results
from regrex.evaluation.score_source import ScoreSource, as_score_source
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import validate_dna_sequence
from regrex.utils.sequence_utils import parse_region

logger = setup_logger(__name__)


@dataclass
class ValidatedEnhancerResult:
    """Outputs from a validated enhancer evaluation run.

    Every table carries ``model`` (the entry name) and ``cohort`` (the entry's
    matched cohort, or ``None`` for an independent entry) as its first columns.
    ``accounting_table`` has one row per entry with ``n_input_rows`` (rows in the
    loaded enhancer table), ``n_scored_rows`` (rows that survived input filtering
    and scoring), ``n_matched_rows`` (rows whose enhancer ID is retained by every
    cohort member; equals ``n_scored_rows`` for an independent entry) and
    ``n_evaluated_rows`` (rows that entered the metrics after any shared-target
    restriction). ``n_input_rows`` equals ``n_evaluated_rows`` plus the entry's
    rows in ``skipped_table``.
    """

    summary_table: pd.DataFrame
    per_row_table: pd.DataFrame
    skipped_table: pd.DataFrame
    accounting_table: pd.DataFrame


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
    return _slugify(name) or "model"


def _slugify(text: str) -> str:
    """Collapse characters outside ``[A-Za-z0-9._-]`` to ``_`` and strip edge underscores.

    A result made only of dots (``.`` or ``..``) is returned empty so it can never name
    the current or parent directory. Results never start with ``_``, which keeps
    ``plots/_cohorts/`` free for cohort comparisons.
    """
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    return "" if set(slug) <= {"."} else slug


COHORT_PLOTS_DIR = "_cohorts"
"""Directory under ``plots/`` holding one comparison directory per declared cohort."""

_SLUG_WIDENINGS = 4  # basename slug, parent-qualified, full name, digest-qualified
_MAX_SLUG_CHARS = 100  # well under the usual 255-byte limit for one path component
_DIGEST_CHARS = 10


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:_DIGEST_CHARS]


def _bounded(slug: str, source: str) -> str:
    """Return ``slug`` unchanged when it is short enough, else its head plus a digest of ``source``.

    Slugs are ASCII, so characters equal bytes. The digest keeps distinct sources distinct
    after truncation.
    """
    if len(slug) <= _MAX_SLUG_CHARS:
        return slug
    return f"{slug[: _MAX_SLUG_CHARS - _DIGEST_CHARS - 1]}-{_digest(source)}"


def _widened_entry_slug(name: str, level: int) -> str:
    base = model_output_subdir(name)
    if level == 0:
        return _bounded(base, name)
    if level == 1:
        parent = Path(name).parent.name if "/" in name else ""
        return _bounded(_slugify(f"{parent}_{base}") if parent else base, name)
    if level == 2:
        return _bounded(_slugify(name) or base, name)
    return f"{base[: _MAX_SLUG_CHARS - _DIGEST_CHARS - 1]}-{_digest(name)}"


def entry_plot_subdirs(names: Iterable[str]) -> dict[str, str]:
    """Map each validated-enhancer entry name to a distinct per-entry plot directory name.

    Every name starts at :func:`model_output_subdir`. Names whose directory would
    collide with another's, compared case-insensitively so case-insensitive
    filesystems stay safe, are widened step by step: the parent directory is
    prepended (``c1/m_full`` -> ``c1_m_full``), then the whole name is used, then a
    short digest of the name is appended. Only colliding names change, so a manifest
    without collisions keeps the plain :func:`model_output_subdir` names. A name longer
    than 100 characters keeps its first 89 characters plus a digest of the full name,
    so deep checkpoint paths stay valid directory names. The mapping depends on the set
    of names, not their order.

    Raises:
        ValueError: If two distinct names still share a directory after every
            widening (only possible for a digest collision).
    """
    levels = dict.fromkeys(names, 0)
    while True:
        labels = {name: _widened_entry_slug(name, level) for name, level in levels.items()}
        counts = Counter(label.casefold() for label in labels.values())
        colliding = sorted(name for name, label in labels.items() if counts[label.casefold()] > 1)
        if not colliding:
            return labels
        widenable = [name for name in colliding if levels[name] < _SLUG_WIDENINGS - 1]
        if not widenable:
            msg = f"Validated-enhancer entries {colliding} cannot be given distinct plot directories; rename one."
            logger.error(msg)
            raise ValueError(msg)
        for name in widenable:
            levels[name] += 1


def cohort_plot_subdirs(cohorts: Iterable[str]) -> dict[str, str]:
    """Map each declared cohort to its comparison directory name under ``plots/_cohorts/``.

    The name is the cohort with characters outside ``[A-Za-z0-9._-]`` collapsed to
    ``_`` (``"cohort"`` when nothing remains). Names longer than 100 characters are
    shortened like entry names (first 89 characters plus a digest of the cohort).

    Raises:
        ValueError: If two cohorts map to the same directory (compared
            case-insensitively); the message names both so one can be renamed.
    """
    labels = {cohort: _bounded(_slugify(cohort) or "cohort", cohort) for cohort in dict.fromkeys(cohorts)}
    by_label: dict[str, list[str]] = {}
    for cohort, label in labels.items():
        by_label.setdefault(label.casefold(), []).append(cohort)
    clashes = sorted(sorted(group) for group in by_label.values() if len(group) > 1)
    if clashes:
        msg = (
            f"Cohorts {clashes} would share one comparison plot directory under plots/{COHORT_PLOTS_DIR}/; "
            "rename them so they differ in letters, digits, '.', '_' or '-' (ignoring case)."
        )
        logger.error(msg)
        raise ValueError(msg)
    return labels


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


def validate_cohort_enhancer_ids(table: pd.DataFrame, *, cohort: str, entry: ValidatedEnhancerEntry) -> None:
    """Check that a matched cohort's enhancer table identifies every row once.

    Cohort members are matched on ``entry.enhancer_id_column``, so the check
    runs on the table as loaded, before any member-specific filter
    (``species_filter``, the member's ``target_to_track``, ...). Checking only
    the rows each member retains would accept two different input rows that
    share an ID as "the same enhancer" whenever the members keep different ones.

    Raises:
        ValueError: If the ID column is absent or any ID is missing or repeated.
            The message names the cohort, the table and the column.
    """
    column = entry.enhancer_id_column
    where = f"Cohort '{cohort}': enhancer table {entry.enhancer_table}"
    if column not in table.columns:
        msg = f"{where} has no '{column}' column to match cohort members on."
        logger.error(msg)
        raise ValueError(msg)
    ids = table[column]
    n_missing = int(ids.isna().sum())
    if n_missing:
        msg = f"{where} has {n_missing} row(s) with a missing '{column}'; matched comparison needs an ID on every row."
        logger.error(msg)
        raise ValueError(msg)
    duplicated = sorted(map(str, ids[ids.duplicated()].unique()))
    if duplicated:
        shown = duplicated[:5] + (["..."] if len(duplicated) > 5 else [])
        msg = (
            f"{where} repeats {len(duplicated)} '{column}' value(s) ({shown}); matched comparison needs one row per "
            "enhancer ID. Give each row a unique ID, or split the table so every cohort member sees one row per ID."
        )
        logger.error(msg)
        raise ValueError(msg)


def _ids_as_strings(values: pd.Series) -> pd.Series:
    """Serialize enhancer IDs as nullable strings.

    Entries in one manifest may draw IDs of different native types (integers in
    one table, strings in another); their tables are concatenated and written to
    one Parquet file, which needs a single column type.
    """
    return values.map(lambda value: pd.NA if pd.isna(value) else str(value)).astype("string")


def _filter_input_table(
    entry: ValidatedEnhancerEntry,
    skipped: list[dict[str, object]],
    table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Pre-filter the enhancer table, recording dropped rows.

    ``table`` is loaded from ``entry.enhancer_table`` when omitted; pass an
    already-loaded frame to avoid re-reading it. Applies, in order:
      1. Optional species filter (``entry.species_filter``), recorded as
         ``species_filter`` skips.
      2. Missing-target filter on ``entry.target_column`` (null/blank labels).
      3. Missing-sequence filter when ``entry.sequence_column`` is set, else
         a missing-coordinate filter on ``entry.coord_column``.
      4. Unmapped-target-label filter (labels mapped to ``None``/``[]``).
      5. Missing-class filter when ``entry.class_column`` is set.
    """
    table = load_table(entry.enhancer_table) if table is None else table

    if entry.species_filter is not None:
        keep = table[entry.species_column].isin(entry.species_filter)
        n_filtered = int((~keep).sum())
        if n_filtered > 0:
            logger.info("Dropping %d rows outside species_filter %s", n_filtered, entry.species_filter)
            _record_skip(
                rows=table[~keep],
                enhancer_id_column=entry.enhancer_id_column,
                target_column=entry.target_column,
                drop_reason="species_filter",
                skipped=skipped,
            )
        table = table[keep].copy()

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

    ``GenomicData`` never drops rows: it raises
    :class:`~regrex.data.inputs.genomic_data.GenomicRegionError` naming every row it
    cannot fetch (malformed or inverted coordinates, unknown assembly, chromosome
    missing from the FASTA or shorter than ``model.input_length``, region beyond the
    chromosome end, or a failed or short FASTA read). Those rows are recorded as
    ``fetch_failed`` with their reason logged, removed by position from the returned
    table, and construction is retried with the rows that remain. Regions longer
    than ``model.input_length`` are centre-cropped (not dropped).

    Raises:
        ValueError: If no rows can be fetched.
    """
    multi_assembly = not (len(entry.fasta) == 1 and "_default" in entry.fasta)
    assembly_column = entry.species_column if multi_assembly else None
    genome_paths: dict[str, str | Path] = dict(entry.fasta)

    while True:
        try:
            genomic_data = GenomicData.from_model(
                regions=table,
                genome_path=genome_paths,
                model=model,
                coord_column=entry.coord_column,
                assembly_column=assembly_column,
            )
            break
        except GenomicRegionError as exc:
            dropped_positions = [position for position, _reason in exc.failures]
            assert dropped_positions, "GenomicRegionError without failing rows"
            for _position, reason in exc.failures:
                logger.warning("Dropping unfetchable enhancer row (fetch_failed): %s", reason)
            _record_skip(
                rows=table.iloc[dropped_positions],
                enhancer_id_column=entry.enhancer_id_column,
                target_column=entry.target_column,
                drop_reason="fetch_failed",
                skipped=skipped,
            )
            keep_mask = np.ones(len(table), dtype=bool)
            keep_mask[dropped_positions] = False
            table = table.iloc[keep_mask].reset_index(drop=True)
            if table.empty:
                msg = "No enhancer rows could be fetched from the FASTA genomes; see the fetch_failed reasons above."
                logger.error(msg)
                raise ValueError(msg) from exc
    assert len(genomic_data) == len(table), (len(genomic_data), len(table))

    batch_scores: list[torch.Tensor] = []
    with torch.no_grad():
        for _start, _end, batch in genomic_data.iter_onehot_batches(batch_size=entry.batch_size):
            output = model.forward_onehot(batch, species=entry.species)
            _validate_forward_output(output)
            batch_scores.append(output.mean(dim=1).cpu())

    return torch.cat(batch_scores, dim=0), table


def _parse_coordinate(coord: object) -> tuple[str, int, int] | None:
    """Parse a coordinate with :func:`regrex.utils.sequence_utils.parse_region`.

    Returns ``None`` when the value is malformed or does not describe a
    non-empty, non-negative half-open interval.
    """
    try:
        chrom, start, end = parse_region(str(coord).strip())
    except (TypeError, ValueError):
        return None
    if not chrom or start < 0 or end <= start:
        return None
    return chrom, start, end


def _score_from_bigwig(
    table: pd.DataFrame,
    entry: ValidatedEnhancerEntry,
    reader: BigWigSignalReader,
    skipped: list[dict[str, object]],
) -> tuple[torch.Tensor, pd.DataFrame]:
    """Score each enhancer by reading measured signal from per-cell-type bigWigs.

    For every row, the coordinate in ``entry.coord_column`` is summarized with
    ``entry.signal_summary`` (``"mean"``/``"max"``) over each track's bigWig,
    producing a ``(n_kept, num_tracks)`` score tensor. Rows with malformed
    coordinates are recorded as ``invalid_coordinate``; rows whose chromosome is
    absent from the bigWigs (or otherwise unqueryable) as ``fetch_failed``.

    Raises:
        ValueError: If no rows could be scored.
    """
    track_names = reader.track_names
    coords = table[entry.coord_column].tolist()

    kept_positions: list[int] = []
    kept_scores: list[list[float]] = []
    skip_positions: dict[str, list[int]] = {"invalid_coordinate": [], "fetch_failed": []}

    for pos, coord in enumerate(coords):
        parsed = _parse_coordinate(coord)
        if parsed is None:
            skip_positions["invalid_coordinate"].append(pos)
            continue
        chrom, start, end = parsed
        row_scores: list[float] = []
        failed = False
        for name in track_names:
            value = reader.summarize(name, chrom, start, end, entry.signal_summary)
            if value is None:
                failed = True
                break
            row_scores.append(value)
        if failed:
            skip_positions["fetch_failed"].append(pos)
            continue
        kept_positions.append(pos)
        kept_scores.append(row_scores)

    for drop_reason, positions in skip_positions.items():
        if positions:
            logger.warning("Dropping %d rows (%s) in bigWig scoring", len(positions), drop_reason)
            _record_skip(
                rows=table.iloc[positions],
                enhancer_id_column=entry.enhancer_id_column,
                target_column=entry.target_column,
                drop_reason=drop_reason,
                skipped=skipped,
            )

    if not kept_positions:
        msg = "No enhancer coordinates could be scored from the bigWig tracks."
        logger.error(msg)
        raise ValueError(msg)

    table = table.iloc[kept_positions].reset_index(drop=True)
    scores = torch.tensor(kept_scores, dtype=torch.float32)
    return scores, table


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


def _build_per_row_table(
    *,
    table: pd.DataFrame,
    entry: ValidatedEnhancerEntry,
    model_name: str,
    track_names: list[str],
    label_to_track_indices: dict[str, list[int]],
    per_row_metrics: ValidatedEnhancerPerRow,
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
    n_input_rows: int
    """Rows in the loaded enhancer table before any filtering (the original population)."""


def supported_labels(entry: ValidatedEnhancerEntry, track_names: list[str]) -> set[str]:
    """Return the target labels a model with ``track_names`` can predict.

    A label is supported when at least one of its mapped tracks is in
    ``track_names``; labels mapped to ``None``/``[]`` are unsupported.
    """
    names = set(track_names)
    return {
        label for label, tracks in entry.target_to_track.items() if tracks and any(track in names for track in tracks)
    }


def score_validated_enhancer_entry(
    entry: ValidatedEnhancerEntry, model: ScoreSource | BaseModel, table: pd.DataFrame | None = None
) -> _ScoredEntry:
    """Pre-filter the enhancer table and score every row (no metrics yet).

    ``model`` may be a :class:`~regrex.evaluation.score_source.ScoreSource` or a
    plain :class:`~regrex.models.base.BaseModel` (wrapped automatically). Split
    out from metric finalization so the evaluator can compute a shared target
    set across models before ranking (see
    :func:`finalize_validated_enhancer_entry`). Pass ``table`` to reuse an
    already-loaded enhancer table (e.g. the one used for validation).
    """
    source = as_score_source(model)
    skipped_rows: list[dict[str, object]] = []

    table = load_table(entry.enhancer_table) if table is None else table
    n_input_rows = len(table)
    table = _filter_input_table(entry=entry, skipped=skipped_rows, table=table)
    if table.empty:
        msg = "No rows remain after filtering missing/unmapped validated enhancer rows."
        logger.error(msg)
        raise ValueError(msg)

    track_names = source.track_names(entry.species)
    table = table.reset_index(drop=True)
    scores, table = source.score(table=table, entry=entry, skipped=skipped_rows)
    _validate_scored_output(scores=scores, table=table, track_names=track_names)

    return _ScoredEntry(
        entry=entry,
        table=table,
        scores=scores,
        track_names=track_names,
        skipped_rows=skipped_rows,
        n_input_rows=n_input_rows,
    )


def _validate_scored_output(scores: torch.Tensor, table: pd.DataFrame, track_names: list[str]) -> None:
    """Validate the ``(N, C)`` contract returned by a score source."""
    if not isinstance(scores, torch.Tensor):
        msg = f"ScoreSource.score() must return scores as a torch.Tensor, got {type(scores).__name__}."
        logger.error(msg)
        raise TypeError(msg)
    if not isinstance(table, pd.DataFrame):
        msg = f"ScoreSource.score() must return a pandas DataFrame, got {type(table).__name__}."
        logger.error(msg)
        raise TypeError(msg)
    expected_shape = (len(table), len(track_names))
    if scores.ndim != 2 or tuple(scores.shape) != expected_shape:
        msg = f"ScoreSource.score() must return scores with shape (N, C)={expected_shape}, got {tuple(scores.shape)}."
        logger.error(msg)
        raise ValueError(msg)
    if not torch.isfinite(scores).all():
        n_nonfinite = int((~torch.isfinite(scores)).sum().item())
        msg = f"ScoreSource.score() returned {n_nonfinite} non-finite score value(s)."
        logger.error(msg)
        raise ValueError(msg)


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


def _restrict_to_shared_enhancers(scored: _ScoredEntry, shared_enhancer_ids: set[object]) -> _ScoredEntry:
    """Return ``scored`` restricted to enhancer IDs retained by every cohort member."""
    entry = scored.entry
    keep = scored.table[entry.enhancer_id_column].isin(shared_enhancer_ids).to_numpy()
    dropped = scored.table[~keep]
    if len(dropped) > 0:
        logger.info("Restricting to shared enhancer rows: dropping %d source-specific rows", len(dropped))
        _record_skip(
            rows=dropped,
            enhancer_id_column=entry.enhancer_id_column,
            target_column=entry.target_column,
            drop_reason="not_shared_enhancer",
            skipped=scored.skipped_rows,
        )
    return _ScoredEntry(
        entry=entry,
        table=scored.table[keep].reset_index(drop=True),
        scores=scored.scores[keep],
        track_names=scored.track_names,
        skipped_rows=scored.skipped_rows,
        n_input_rows=scored.n_input_rows,
    )


def finalize_validated_enhancer_entry(
    scored: _ScoredEntry,
    output_dir: Path,
    shared_labels: set[str] | None = None,
    shared_enhancer_ids: set[object] | None = None,
    plots_subdir: str | None = None,
) -> ValidatedEnhancerResult:
    """Compute metrics, the per-row table, plots and row accounting from a scored entry.

    When ``shared_enhancer_ids`` is given (a matched cohort), rows retained only
    by this entry are removed before metrics are computed. When ``shared_labels``
    is given, both the remaining rows and the ranking candidate set are
    restricted to those labels, so top-1 / rank / specificity are comparable
    across models with different track vocabularies. When it is ``None`` the
    model's full track set is used (default single-model behaviour). The caller
    decides both sets; an independent entry passes ``None`` for the IDs.

    Per-entry figures go to ``output_dir/plots/<plots_subdir>/``. A multi-entry
    caller passes the entry's directory from :func:`entry_plot_subdirs` so entries
    never share one; ``None`` uses :func:`entry_plot_subdirs` for the entry name alone,
    with the same length bound.
    """
    n_scored_rows = len(scored.table)
    if shared_enhancer_ids is not None:
        scored = _restrict_to_shared_enhancers(scored, shared_enhancer_ids)
    n_matched_rows = len(scored.table)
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
    if not any(label_to_track_indices.values()):
        msg = (
            f"No target label for entry '{entry.name}' resolves to a model track "
            "(every mapped track is absent from the candidate set); check "
            "target_to_track against model.target_names."
        )
        logger.error(msg)
        raise ValueError(msg)
    n_tracks = scores.shape[1]
    target_mask = _build_target_mask(
        labels=table[entry.target_column].astype(str).tolist(),
        label_to_track_indices=label_to_track_indices,
        n_tracks=n_tracks,
    )

    per_row_metrics = compute_validated_enhancer_per_row(scores=scores, target_mask=target_mask, topk=entry.topk)

    summary: dict[str, float] = {}
    for metric_name in entry.metrics:
        summary.update(compute_validated_enhancer_metric(metric_name=metric_name, per_row=per_row_metrics))

    model_name = entry.name
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = (
        output_dir
        / "plots"
        / (plots_subdir if plots_subdir is not None else entry_plot_subdirs([model_name])[model_name])
    )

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
    per_row_df["enhancer_id"] = _ids_as_strings(per_row_df["enhancer_id"])

    skipped_df = pd.DataFrame(skipped_rows, columns=["enhancer_id", "target_label", "drop_reason"])
    skipped_df["enhancer_id"] = _ids_as_strings(skipped_df["enhancer_id"])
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
        ],
        columns=["model", "entry_type", "metric", "value"],
    )

    n_evaluated_rows = len(per_row_df)
    if n_evaluated_rows + len(skipped_df) != scored.n_input_rows:
        msg = (
            f"Row accounting for entry '{model_name}' does not reconcile: {scored.n_input_rows} input rows but "
            f"{n_evaluated_rows} evaluated + {len(skipped_df)} skipped."
        )
        logger.error(msg)
        raise RuntimeError(msg)
    accounting_df = pd.DataFrame(
        [
            {
                "model": model_name,
                "n_input_rows": scored.n_input_rows,
                "n_scored_rows": n_scored_rows,
                "n_matched_rows": n_matched_rows,
                "n_evaluated_rows": n_evaluated_rows,
            }
        ]
    )
    for frame in (summary_df, per_row_df, skipped_df, accounting_df):
        frame.insert(1, "cohort", entry.cohort)
    logger.info(
        "Entry '%s' (cohort %s): %d input rows -> %d scored -> %d matched -> %d evaluated",
        model_name,
        entry.cohort,
        scored.n_input_rows,
        n_scored_rows,
        n_matched_rows,
        n_evaluated_rows,
    )

    plot_validated_enhancer_results(per_row=per_row_df, output_dir=plots_dir)

    return ValidatedEnhancerResult(
        summary_table=summary_df,
        per_row_table=per_row_df,
        skipped_table=skipped_df,
        accounting_table=accounting_df,
    )


def run_validated_enhancer_eval(
    entry: ValidatedEnhancerEntry,
    model: ScoreSource | BaseModel,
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
    set is used. (For a matched cohort the evaluator intersects supported labels
    and enhancer IDs across the cohort's entries before finalizing.)

    The summary, per-row, and skipped DataFrames all carry a ``model`` column
    but are **not** written to disk here; the caller concatenates them across
    models and writes the combined tables at the top level of ``output_dir``.

    Args:
        entry: Manifest entry describing the table, target mapping, and metrics.
        model: Loaded ``BaseModel`` (or a ``ScoreSource``) that produces
            per-track predictions for each enhancer.
        output_dir: Root of the eval output; per-model plots are written under
            ``output_dir/plots/<model_slug>/``.

    Returns:
        ``ValidatedEnhancerResult`` with the summary, per-row, and skipped tables.
    """
    source = as_score_source(model)
    try:
        table = load_table(entry.enhancer_table)
        validate_validated_enhancer_entry(entry=entry, model=source, table=table)
        scored = score_validated_enhancer_entry(entry=entry, model=source, table=table)
        shared_labels = supported_labels(entry, scored.track_names) if entry.restrict_to_shared_targets else None
        return finalize_validated_enhancer_entry(scored=scored, output_dir=output_dir, shared_labels=shared_labels)
    finally:
        source.close()
