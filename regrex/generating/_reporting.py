"""Optional W&B reporting for a generation run.

Every function here returns without logging when no W&B run is active, so a design
behaves the same offline, with logging disabled and with no credentials present.
Nothing here decides a candidate, a score or a file on disk: the writers in
:mod:`regrex.generating._artifacts` own the run's required outputs and
:mod:`regrex.generating.evaluation` owns scoring and ordering.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
import wandb

from regrex.generating._artifacts import RunOutputContext, aggregate_target_metadata
from regrex.generating.edit_policy import EditAccounting
from regrex.generating.loss_composition import LOSS_DIAGNOSTIC_NAMES
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def compute_sequence_stats(x: torch.Tensor) -> dict[str, float]:
    """Compute GC content and nucleotide composition from a one-hot tensor.

    Args:
        x (torch.Tensor): One-hot encoded sequence tensor of shape ``(4, L)`` or ``(B, 4, L)``.
            Channels are ordered A, C, G, T.
            If batched, stats are computed for the first sequence only.

    Returns:
        Dict with keys ``gc_content``, ``frac_A``, ``frac_C``, ``frac_G``, ``frac_T``.
        All values are fractions in [0, 1].
    """
    if x.dim() == 3:
        x = x[0]
    # x: (4, L) — channels are A=0, C=1, G=2, T=3
    indices = x.argmax(dim=0)  # (L,)
    length = indices.shape[0]
    counts_A = (indices == 0).sum().item()
    counts_C = (indices == 1).sum().item()
    counts_G = (indices == 2).sum().item()
    counts_T = (indices == 3).sum().item()
    gc = (counts_G + counts_C) / length if length > 0 else 0.0
    return {
        "gc_content": gc,
        "frac_A": counts_A / length if length > 0 else 0.0,
        "frac_C": counts_C / length if length > 0 else 0.0,
        "frac_G": counts_G / length if length > 0 else 0.0,
        "frac_T": counts_T / length if length > 0 else 0.0,
    }


class LoggingWrapper(torch.nn.Module):
    """Wrapper that logs oracle predictions, edit counts, and GC content to W&B.

    Args:
        oracle: The underlying oracle module.
        original_sequence: Starting sequence for edit-count computation.
        log_every_n: Log every N forward calls.
        log_sequences: Whether to store sequence snapshots.
        content_mask: Authoritative biological positions for edit counts, shape ``(1, L)``.
    """

    def __init__(
        self,
        oracle: torch.nn.Module,
        original_sequence: torch.Tensor,
        log_every_n: int = 10,
        log_sequences: bool = True,
        *,
        content_mask: torch.Tensor | None = None,
    ):
        super().__init__()
        self.oracle = oracle
        self.original_sequence = original_sequence
        self.edit_accounting = EditAccounting(original_sequence, content_mask=content_mask)
        self.log_every_n = log_every_n
        self.log_sequences = log_sequences
        self.call_count = 0
        self.iteration = 0
        self.sequence_snapshots: list[dict[str, Any]] = []  # Store sequences at intervals

        # Check if oracle or its inner model uses DataParallel
        self.is_data_parallel = isinstance(oracle, torch.nn.DataParallel) or (
            hasattr(oracle, "model") and isinstance(oracle.model, torch.nn.DataParallel)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the oracle with periodic W&B logging."""
        self.call_count += 1
        predictions = self.oracle(x)

        # Log periodically during optimization
        if self.call_count % self.log_every_n == 0:
            if wandb.run:
                with torch.no_grad():
                    # Calculate number of edits from original
                    n_edits = self.edit_accounting.edit_counts(x)

                    # Logging observes the same realization used for optimization.
                    y = predictions.detach()  # (B, n_tracks)

                    # Compute sequence composition for first sample in batch
                    stats = compute_sequence_stats(x[0])

                    # Log metrics
                    wandb.log(
                        {
                            "generation_realtime__call_count": self.call_count,
                            "generation_realtime__mean_edits": n_edits.to(torch.float32).mean().item(),
                            "generation_realtime__min_edits": n_edits.min().item(),
                            "generation_realtime__max_edits": n_edits.max().item(),
                            "generation_realtime__mean_prediction": y.mean().item(),
                            "generation_realtime__std_prediction": y.std().item(),
                            "generation_realtime__gc_content": stats["gc_content"],
                            "generation_realtime__frac_A": stats["frac_A"],
                            "generation_realtime__frac_C": stats["frac_C"],
                            "generation_realtime__frac_G": stats["frac_G"],
                            "generation_realtime__frac_T": stats["frac_T"],
                        }
                    )

                    # Store sequence snapshot (just the first in batch)
                    if self.log_sequences:
                        # Handle both single-track (B, 1) and multi-track (B, n_tracks)
                        pred_value = y[0].mean().item() if y[0].numel() > 1 else y[0].item()
                        self.sequence_snapshots.append(
                            {
                                "call_count": self.call_count,
                                "sequence": x[0].detach().cpu().clone(),
                                "prediction": pred_value,  # Mean across tracks for multi-track
                                "n_edits": n_edits[0].item(),
                            }
                        )

        return predictions


def log_summary_stats(results: dict[str, Any]) -> None:
    improvements = results["improvements"].squeeze().cpu().numpy()
    logger.info("Generation Summary:")
    logger.info(f"  Improvement: {improvements}")


def log_optimization_history(history: dict[str, Any] | None, *, run_index: int = 0) -> None:
    """Log the complete optimization trajectory to wandb."""

    if not wandb.run or not history:
        return

    logger.info("Logging optimization history to W&B...")

    wandb.run.define_metric("generation__*", step_metric="generation__iteration")

    # Log each iteration's metrics
    mean_edits_list = history.get("mean_edits", [])
    for i, (input_loss, output_loss, total_loss) in enumerate(
        zip(history["input_loss"], history["output_loss"], history["total_loss"], strict=False)
    ):
        entry = {
            "generation__iteration": i + 1,
            "generation__optimization_run": run_index,
            "generation__input_loss": input_loss,
            "generation__output_loss": output_loss,
            "generation__total_loss": total_loss,
        }
        for field in LOSS_DIAGNOSTIC_NAMES:
            values = history.get(field, [])
            if i < len(values):
                entry[f"generation__{field}"] = values[i]
        if i < len(mean_edits_list):
            entry["generation__mean_edits"] = mean_edits_list[i]
        for name, values in history.get("component_losses", {}).items():
            if i < len(values):
                entry[f"generation__component_loss__{name}"] = values[i]
        wandb.log(entry)

    logger.info(f"Logged {len(history['input_loss'])} optimization steps")


def analyze_sequence_changes(original_seq, designed_seq, sequence_snapshots=None):
    """Analyze which positions changed during optimization."""

    original_seq = original_seq.detach().cpu()
    designed_seq = designed_seq.detach().cpu()
    edit_accounting = EditAccounting(original_seq)
    orig_indices = edit_accounting.discrete_indices(original_seq)[0]
    designed_indices = edit_accounting.discrete_indices(designed_seq)[0]
    changed_mask = (orig_indices != designed_indices) & edit_accounting.valid_position_mask
    changed_positions = torch.nonzero(changed_mask, as_tuple=False).flatten()

    changes = {
        "n_changes": int(edit_accounting.edit_counts(designed_seq)[0].item()),
        "positions": changed_positions.cpu().tolist(),
        "changes_per_position": changed_mask.to(torch.int).cpu().tolist(),
    }

    if sequence_snapshots:
        mutation_frequency = torch.zeros_like(orig_indices)
        for snapshot in sequence_snapshots:
            snapshot_sequence = snapshot["sequence"].detach().cpu()
            if snapshot_sequence.ndim == 2:
                snapshot_sequence = snapshot_sequence.unsqueeze(0)
            snap_indices = edit_accounting.discrete_indices(snapshot_sequence)[0]
            mutation_frequency += ((snap_indices != orig_indices) & edit_accounting.valid_position_mask).to(
                mutation_frequency.dtype
            )

        mutation_frequency_array = mutation_frequency.cpu().numpy()
        changes["mutation_frequency"] = mutation_frequency_array.tolist()
        changes["most_mutated_positions"] = np.argsort(mutation_frequency_array)[-10:].tolist()

    return changes


def display_track_names(
    target_metadata: list[dict],
    sparsity_mode: str,
    n_tracks: int,
    per_model_track_names: list[list[str]],
) -> list[str]:
    """Name the ``n_tracks`` prediction columns model by model, in output order.

    Sparse (``"ignore"``) outputs hold only each model's selected tracks, named by
    ``track_names_resolved`` or, for index-based targets, by looking each model's
    ``selected_tracks`` up in that model's own track names. Zero-mode outputs hold every
    track of every model. When the metadata cannot account for every column, the columns
    are numbered rather than given a plausible name.
    """
    names: list[str] = []
    if sparsity_mode != "ignore":
        names = [name for model_names in per_model_track_names for name in model_names]
    elif len(target_metadata) != len(per_model_track_names):
        logger.warning(
            "Cannot name prediction columns: %d metadata entries for %d models",
            len(target_metadata),
            len(per_model_track_names),
        )
    else:
        for meta, model_names in zip(target_metadata, per_model_track_names, strict=True):
            resolved = meta.get("track_names_resolved")
            if resolved:
                names.extend(resolved)
                continue
            for selected in meta.get("selected_tracks", []):
                in_range = isinstance(selected, int) and 0 <= selected < len(model_names)
                names.append(model_names[selected] if in_range else str(selected))
    if len(names) != n_tracks:
        logger.warning("Metadata names %d tracks but predictions have %d columns; numbering them", len(names), n_tracks)
        return [f"track {i}" for i in range(n_tracks)]
    return names


def log_signal_heatmap(
    data: np.ndarray,
    *,
    columns: list[str],
    rows: list[str],
    key: str,
    title: str,
    xlabel: str,
    colorbar_label: str,
    kind: str,
    vmin: float | None = None,
    vmax: float | None = None,
    center: float = 0.0,
) -> None:
    """Log a sequences x tracks heatmap to W&B; diverging maps are centred on ``center``."""
    import matplotlib.pyplot as plt

    from regrex.plotting import plot_heatmap

    if kind == "diverging" and vmin is None and vmax is None:
        half_range = float(np.max(np.abs(np.asarray(data, dtype=float) - center))) or 1.0
        vmin, vmax = center - half_range, center + half_range
    fig = plot_heatmap(
        np.asarray(data, dtype=float),
        row_labels=rows,
        col_labels=columns,
        kind=kind,  # type: ignore[arg-type]
        vmin=vmin,
        vmax=vmax,
        colorbar_label=colorbar_label,
        xlabel=xlabel,
        ylabel="Sequence",
        title=title,
        max_tick_labels=max(len(columns), len(rows)),  # the figure grows with the track count
        figsize=(max(6.0, len(columns) * 0.18), len(rows) * 0.45 + 1.4),
    )
    wandb.log({key: wandb.Image(fig)})
    plt.close(fig)


def log_sequence_analysis(
    results: dict[str, Any], sequence_snapshots=None, context: RunOutputContext | None = None
) -> None:
    """Log signal heatmaps comparing original, target, and designed sequences."""

    if not wandb.run:
        return

    logger.info("Creating signal heatmaps for W&B...")

    # Get predictions — ensure at least 1-D after squeeze for single-track cases
    original_pred = np.atleast_1d(results["original_predictions"].squeeze().cpu().numpy())  # (n_tracks,)
    targets_derived_from_model = bool(results.get("targets_derived_from_model", False))
    target_pred = (
        None if targets_derived_from_model else np.atleast_1d(results["target_predictions"].squeeze().cpu().numpy())
    )
    designed_preds = results["designed_predictions"].cpu().numpy()  # (n_seqs, n_tracks) or (n_tracks,)

    # Handle single vs multiple sequences
    if designed_preds.ndim == 1:
        designed_preds = designed_preds[np.newaxis, :]  # (1, n_tracks)

    # Get track names if available
    target_metadata = results.get("target_metadata", [])
    agg_meta = aggregate_target_metadata(target_metadata)
    track_names_resolved = agg_meta["track_names_resolved"]
    sparsity_mode = agg_meta["sparsity_mode"]

    n_tracks = len(original_pred)
    n_seqs = designed_preds.shape[0]
    # The run records the names its oracles produce; fall back to the targets' metadata
    # when that record is missing or does not cover every prediction column.
    column_names = results["prediction_track_names"]
    if column_names is None or len(column_names) != n_tracks:
        column_names = display_track_names(
            target_metadata, sparsity_mode, n_tracks, context.per_model_track_names if context else []
        )

    comparison_rows = [original_pred[np.newaxis, :]]
    row_labels = ["Original"]
    if target_pred is not None:
        comparison_rows.append(target_pred[np.newaxis, :])
        row_labels.append("Target")
    n_shown = min(5, n_seqs)
    comparison_rows.append(designed_preds[:n_shown])
    row_labels.extend(f"Designed_{i + 1}" for i in range(n_shown))
    data_matrix = np.vstack(comparison_rows)

    # Create heatmap
    heatmap_title = (
        "Signal Comparison: Objective Tracks"
        if sparsity_mode == "zero"
        else f"Signal Comparison: Selected Tracks ({len(column_names)})"
    )
    log_signal_heatmap(
        data_matrix,
        columns=column_names,
        rows=row_labels,
        key="signals/heatmap_all_tracks",
        title=heatmap_title,
        xlabel="Tracks",
        colorbar_label="Signal Value",
        kind="diverging",
    )

    # Create normalized version (per-sequence scaling)
    data_matrix_norm = data_matrix.copy()
    for i in range(data_matrix_norm.shape[0]):
        row = data_matrix_norm[i]
        row_min, row_max = row.min(), row.max()
        if row_max - row_min > 1e-10:  # Avoid division by zero
            data_matrix_norm[i] = (row - row_min) / (row_max - row_min)

    normalized_title = (
        "Normalized Signal: Objective Tracks (Per-Sequence Scaling)"
        if sparsity_mode == "zero"
        else "Normalized Signal: Selected Tracks (Per-Sequence Scaling)"
    )
    log_signal_heatmap(
        data_matrix_norm,
        columns=column_names,
        rows=row_labels,
        key="signals/heatmap_all_tracks_normalized",
        title=normalized_title,
        xlabel="Tracks",
        colorbar_label="Normalized Signal (0-1 per sequence)",
        kind="sequential",
        vmin=0.0,
        vmax=1.0,
    )

    # If sparsity_mode="zero", create focused heatmaps for just the targeted tracks
    # (Main heatmaps above already show only selected tracks when sparsity_mode="ignore")
    if sparsity_mode == "zero" and track_names_resolved and len(track_names_resolved) < n_tracks:
        # Extract only the targeted track columns from the full data matrix
        track_indices = agg_meta["prediction_indices"]
        if track_indices:
            data_matrix_focused = data_matrix[:, track_indices]
        else:
            data_matrix_focused = data_matrix
        targeted_track_names = track_names_resolved
        signal_values = agg_meta["signal_values"]
        center_val = 0.0 if targets_derived_from_model else float(np.mean(signal_values)) if signal_values else 0.0

        log_signal_heatmap(
            data_matrix_focused,
            columns=targeted_track_names,
            rows=row_labels,
            key="signals/heatmap_targeted_tracks",
            title="Signal Comparison: Targeted Tracks",
            xlabel="Targeted Tracks",
            colorbar_label="Signal Value",
            kind="diverging",
            center=center_val,
        )

        # Create normalized version for targeted tracks
        data_matrix_focused_norm = data_matrix_focused.copy()
        for i in range(data_matrix_focused_norm.shape[0]):
            row = data_matrix_focused_norm[i]
            row_min, row_max = row.min(), row.max()
            if row_max - row_min > 1e-10:
                data_matrix_focused_norm[i] = (row - row_min) / (row_max - row_min)

        log_signal_heatmap(
            data_matrix_focused_norm,
            columns=targeted_track_names,
            rows=row_labels,
            key="signals/heatmap_targeted_tracks_normalized",
            title="Normalized Signal: Targeted Tracks (Per-Sequence Scaling)",
            xlabel="Targeted Tracks",
            colorbar_label="Normalized Signal (0-1 per sequence)",
            kind="sequential",
            vmin=0.0,
            vmax=1.0,
        )

        # Log per-track comparison as table for targeted tracks
        comparison_data = []
        for j, track_name in enumerate(targeted_track_names):
            idx = track_indices[j] if track_indices else j
            orig_val = original_pred[idx]
            best_designed_val = designed_preds[0, idx]
            improvement = best_designed_val - orig_val
            row = [track_name, f"{orig_val:.4f}"]
            if target_pred is not None:
                row.append(f"{target_pred[idx]:.4f}")
            row.extend([f"{best_designed_val:.4f}", f"{improvement:+.4f}"])
            comparison_data.append(row)

        wandb.log(
            {
                "signals/track_comparison_table": wandb.Table(
                    columns=(
                        ["Track", "Original", "Designed (Best)", "Improvement"]
                        if targets_derived_from_model
                        else ["Track", "Original", "Target", "Designed (Best)", "Improvement"]
                    ),
                    data=comparison_data,
                )
            }
        )

    logger.info("Signal heatmaps logged to W&B")


def log_results(results: dict[str, Any], context: RunOutputContext | None = None) -> None:
    """Log results to wandb as tables and summary metrics."""

    if not wandb.run:  # Check if wandb is initialized
        logger.info("W&B not initialized, skipping logging")
        return

    logger.info("Logging results to W&B...")

    # Log sequence analysis and changes
    log_sequence_analysis(results, results.get("sequence_snapshots"), context)

    # --- Design summary table ---
    history = results["optimization_history"]
    improvements = results["improvements"]
    orig_pred = results["original_predictions"]
    des_pred = results["designed_predictions"]
    targets_derived_from_model = bool(results.get("targets_derived_from_model", False))
    target_pred = None if targets_derived_from_model else results["target_predictions"]

    target_metadata = results.get("target_metadata", [])
    agg_meta = aggregate_target_metadata(target_metadata)
    track_names_resolved = agg_meta["track_names_resolved"] or []
    track_indices = agg_meta["prediction_indices"]

    # Per-track design table
    design_per_track_rows = []
    if track_names_resolved:
        for j, name in enumerate(track_names_resolved):
            if track_indices:
                idx = track_indices[j]
            else:
                idx = j
            o_val = orig_pred[0, idx].item()
            d_val = des_pred[0, idx].item()
            imp_val = d_val - o_val
            row = [name, f"{o_val:.4f}"]
            if target_pred is not None:
                row.append(f"{target_pred[0, idx].item():.4f}")
            row.extend([f"{d_val:.4f}", f"{imp_val:+.4f}"])
            design_per_track_rows.append(row)

    # Design aggregate summary
    mean_improvement = improvements.mean().item()
    design_summary_rows = [
        ["improvement (mean)", f"{mean_improvement:.4f}"],
        ["original_prediction (mean)", f"{orig_pred.mean().item():.4f}"],
        ["designed_prediction (mean)", f"{des_pred.mean().item():.4f}"],
        ["design_length", str(results["model_info"]["design_length"])],
    ]
    if target_pred is not None:
        design_summary_rows.insert(3, ["target_prediction (mean)", f"{target_pred.mean().item():.4f}"])

    # Add sequence composition to summary
    orig_stats = results.get("original_stats", {})
    des_stats_list = results.get("designed_stats", [])
    if orig_stats:
        design_summary_rows.append(["original_gc_content", f"{orig_stats['gc_content']:.4f}"])
        design_summary_rows.append(
            [
                "original_composition",
                f"A={orig_stats['frac_A']:.3f} C={orig_stats['frac_C']:.3f} "
                f"G={orig_stats['frac_G']:.3f} T={orig_stats['frac_T']:.3f}",
            ]
        )
    if des_stats_list:
        best_stats = des_stats_list[0]
        design_summary_rows.append(["designed_gc_content", f"{best_stats['gc_content']:.4f}"])
        design_summary_rows.append(
            [
                "designed_composition",
                f"A={best_stats['frac_A']:.3f} C={best_stats['frac_C']:.3f} "
                f"G={best_stats['frac_G']:.3f} T={best_stats['frac_T']:.3f}",
            ]
        )
        design_summary_rows.append(["gc_content_delta", f"{best_stats['gc_content'] - orig_stats['gc_content']:+.4f}"])

    # --- Optimization summary table ---
    optimization_rows = []
    if history and "input_loss" in history:
        optimization_rows.append(["num_iterations", str(len(history["input_loss"]))])
        if history["input_loss"]:
            optimization_rows.extend(
                [
                    ["initial_input_loss", f"{history['input_loss'][0]:.6f}"],
                    ["initial_output_loss", f"{history['output_loss'][0]:.6f}"],
                    ["initial_total_loss", f"{history['total_loss'][0]:.6f}"],
                    ["final_input_loss", f"{history['input_loss'][-1]:.6f}"],
                    ["final_output_loss", f"{history['output_loss'][-1]:.6f}"],
                    ["final_total_loss", f"{history['total_loss'][-1]:.6f}"],
                ]
            )
    if history and "mean_edits" in history and history["mean_edits"]:
        optimization_rows.extend(
            [
                ["final_mean_edits", f"{history['mean_edits'][-1]:.1f}"],
                ["max_mean_edits", f"{max(history['mean_edits']):.1f}"],
            ]
        )

    # --- Edit count table ---
    edit_count_rows = []
    seq_len = results["model_info"]["design_length"]
    if results.get("edit_counts") is not None:
        edit_counts = results["edit_counts"]
        for i in range(edit_counts.shape[0]):
            n_edits = int(edit_counts[i].item())
            edit_pct = 100.0 * n_edits / seq_len
            edit_count_rows.append([f"Original vs Designed_{i + 1}", n_edits, f"{edit_pct:.1f}%"])

    if results.get("pairwise_edit_counts") is not None:
        pairwise = results["pairwise_edit_counts"]
        n_seqs = pairwise.shape[0]
        for i in range(n_seqs):
            for j in range(i + 1, n_seqs):
                n_edits = int(pairwise[i, j].item())
                edit_pct = 100.0 * n_edits / seq_len
                edit_count_rows.append([f"Designed_{i + 1} vs Designed_{j + 1}", n_edits, f"{edit_pct:.1f}%"])

    # Log all tables
    tables_to_log = {
        "design/summary": wandb.Table(columns=["Metric", "Value"], data=design_summary_rows),
        "generation__summary": wandb.Table(columns=["Metric", "Value"], data=optimization_rows),
    }
    if design_per_track_rows:
        tables_to_log["design/per_track"] = wandb.Table(
            columns=(
                ["Track", "Original", "Designed (Best)", "Improvement"]
                if targets_derived_from_model
                else ["Track", "Original", "Target", "Designed (Best)", "Improvement"]
            ),
            data=design_per_track_rows,
        )
    if edit_count_rows:
        tables_to_log["design/edit_counts"] = wandb.Table(
            columns=["Comparison", "Edit Count", "Edit %"], data=edit_count_rows
        )

    wandb.log(tables_to_log)

    # Set key metrics as run summary for cross-run comparison
    wandb.run.summary["design/improvement"] = mean_improvement
    wandb.run.summary["design/design_length"] = results["model_info"]["design_length"]
    if history and "input_loss" in history:
        wandb.run.summary["generation__num_iterations"] = len(history["input_loss"])
        if history["total_loss"]:
            wandb.run.summary["generation__final_total_loss"] = history["total_loss"][-1]
        elif "generation__final_total_loss" in wandb.run.summary.keys():
            del wandb.run.summary["generation__final_total_loss"]
    if results.get("edit_counts") is not None:
        wandb.run.summary["design/total_edits"] = int(results["edit_counts"][0].item())
        wandb.run.summary["design/edit_fraction"] = results["edit_counts"][0].item() / seq_len
    if orig_stats:
        wandb.run.summary["design/original_gc_content"] = orig_stats["gc_content"]
    if des_stats_list:
        wandb.run.summary["design/designed_gc_content"] = des_stats_list[0]["gc_content"]

    # Log saved files as artifacts if available
    if results.get("save_paths"):
        try:
            artifact = wandb.Artifact("designed_sequences", type="sequences")
            save_paths = results["save_paths"]

            # Add original sequence
            if save_paths.get("original") and os.path.exists(save_paths["original"]):
                artifact.add_file(save_paths["original"])

            # Add designed sequences (handle list)
            if save_paths.get("designed"):
                designed_paths = save_paths["designed"]
                if isinstance(designed_paths, list):
                    for path in designed_paths:
                        if path and os.path.exists(path):
                            artifact.add_file(path)
                elif os.path.exists(designed_paths):
                    artifact.add_file(designed_paths)

            # Add FASTA
            if save_paths.get("fasta") and os.path.exists(save_paths["fasta"]):
                artifact.add_file(save_paths["fasta"])

            # Add evolution if exists
            if save_paths.get("evolution") and save_paths["evolution"] and os.path.exists(save_paths["evolution"]):
                artifact.add_file(save_paths["evolution"])

            for trajectory_path in save_paths.get("trajectory", []):
                if trajectory_path and os.path.exists(trajectory_path):
                    artifact.add_file(trajectory_path)

            wandb.log_artifact(artifact)
            logger.info("Uploaded sequence files as W&B artifacts")
        except Exception as e:
            logger.warning(f"Could not upload artifacts to W&B: {e}")

    logger.info("W&B logging complete")
