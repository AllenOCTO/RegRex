"""What a generation run writes: sequence files, FASTA and optimization trajectories.

These are the run's required outputs, so a failure here is raised rather than
swallowed: a design whose files did not reach disk has not been produced. Optional
W&B reporting lives in :mod:`regrex.generating._reporting`, and the durable record
with its readback stays in :mod:`regrex.generating._record`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from regrex.generating._methods import history_runs
from regrex.generating._record import _sequences_from_one_hot
from regrex.generating.evaluation import CANDIDATE_ORDER_SAMPLE
from regrex.generating.loss_composition import LOSS_DIAGNOSTIC_NAMES
from regrex.utils.logger import setup_logger
from regrex.utils.track_utils import format_fasta_header

logger = setup_logger(__name__)


@dataclass(frozen=True)
class RunOutputContext:
    """What the writers need about a run beyond its results.

    ``per_model_track_names`` holds one list per oracle, in oracle order;
    ``qualified_track_names`` is the same, with a name two oracles both predict
    prefixed by the oracle it came from. ``log_all_predictions`` asks the FASTA for
    every track the models predict, not only the ones the run designed for.
    """

    output_path: Path
    per_model_track_names: list[list[str]]
    qualified_track_names: list[list[str]]
    log_all_predictions: bool


def aggregate_target_metadata(target_metadata: list[dict]) -> dict:
    """Aggregate per-model metadata dicts into a combined view.

    Concatenates biological names, prediction positions and signal values
    across models. Original oracle indices remain in each model's metadata;
    differing policies are reported as ``mixed``.

    Returns:
        Combined reporting metadata with prediction_indices in the concatenated
        prediction axis; per-oracle track_indices remain original-oracle indices.
    """
    track_names_resolved: list[str] = []
    prediction_indices: list[int] = []
    signal_values: list[float] = []
    track_spec: dict = {}
    modes = {meta["sparsity_mode"] for meta in target_metadata}
    sparsity_mode = next(iter(modes)) if len(modes) == 1 else "mixed" if modes else "ignore"
    offset = 0

    for meta in target_metadata:
        names = meta.get("track_names_resolved")
        if names:
            track_names_resolved.extend(names)
        indices = meta["on_target_prediction_indices"]
        # Offset indices so they refer to the concatenated prediction vector
        prediction_indices.extend(idx + offset for idx in indices)
        sigs = meta.get("signal_values", [])
        signal_values.extend(sigs)
        spec = meta.get("track_spec", {})
        track_spec.update(spec)
        selected = meta["selected_tracks"]
        offset += len(selected) if selected is not None else meta["n_total_tracks"]

    return {
        "track_names_resolved": track_names_resolved or None,
        "prediction_indices": prediction_indices,
        "signal_values": signal_values,
        "track_spec": track_spec,
        "sparsity_mode": sparsity_mode,
        "n_specified_tracks": sum(m.get("n_specified_tracks", 0) for m in target_metadata),
        "n_total_tracks": sum(meta["n_total_tracks"] for meta in target_metadata),
        "n_prediction_tracks": offset,
    }


def save_optimization_trajectories(history: object, *, output_path: Path) -> list[Path]:
    """Persist sampled Ledidi trajectories as compressed NumPy archives."""
    runs = [run for run in history_runs(history) if run.get("trajectory")]
    paths: list[Path] = []
    for run_index, run in enumerate(runs):
        trajectory = run["trajectory"]
        component_names = sorted(trajectory[0].get("component_losses", {}))
        arrays: dict[str, np.ndarray] = {
            "iterations": np.asarray([entry["iteration"] for entry in trajectory], dtype=np.int64),
            "best_sample_index": np.asarray([entry["best_sample_index"] for entry in trajectory], dtype=np.int64),
            "sequence_indices": np.stack([entry["sequence_indices"].numpy() for entry in trajectory]).astype(np.int8),
            "sampled_sequence_indices": np.stack(
                [entry["sampled_sequence_indices"].numpy() for entry in trajectory]
            ).astype(np.int8),
            "nucleotide_probabilities": np.stack(
                [entry["nucleotide_probabilities"].numpy() for entry in trajectory]
            ).astype(np.float32),
            "weights": np.stack([entry["weights"].numpy() for entry in trajectory]).astype(np.float32),
            "batch_input_loss": np.asarray([entry["batch_input_loss"] for entry in trajectory], dtype=np.float32),
            "batch_output_loss": np.asarray([entry["batch_output_loss"] for entry in trajectory], dtype=np.float32),
            "batch_total_loss": np.asarray([entry["batch_total_loss"] for entry in trajectory], dtype=np.float32),
            "input_loss": np.asarray([entry["input_loss"] for entry in trajectory], dtype=np.float32),
            "sampled_input_loss": np.stack([entry["sampled_input_loss"].numpy() for entry in trajectory]).astype(
                np.float32
            ),
            "output_loss": np.asarray([entry["output_loss"] for entry in trajectory], dtype=np.float32),
            "sampled_output_loss": np.stack([entry["sampled_output_loss"].numpy() for entry in trajectory]).astype(
                np.float32
            ),
            "edit_count": np.asarray([entry["edit_count"] for entry in trajectory], dtype=np.int64),
            "sampled_edit_count": np.stack([entry["sampled_edit_count"].numpy() for entry in trajectory]).astype(
                np.int64
            ),
            "total_loss": np.asarray([entry["total_loss"] for entry in trajectory], dtype=np.float32),
            "sampled_total_loss": np.stack([entry["sampled_total_loss"].numpy() for entry in trajectory]).astype(
                np.float32
            ),
        }
        scalar_loss_fields = tuple(f"batch_{name}" for name in LOSS_DIAGNOSTIC_NAMES) + LOSS_DIAGNOSTIC_NAMES
        sampled_loss_fields = tuple(f"sampled_{name}" for name in LOSS_DIAGNOSTIC_NAMES)
        for field in scalar_loss_fields:
            if field in trajectory[0]:
                arrays[field] = np.asarray([entry[field] for entry in trajectory], dtype=np.float32)
        for field in sampled_loss_fields:
            if field in trajectory[0]:
                arrays[field] = np.stack([entry[field].numpy() for entry in trajectory]).astype(np.float32)
        for name in component_names:
            arrays[f"component__{name}"] = np.asarray(
                [entry["component_losses"][name] for entry in trajectory],
                dtype=np.float32,
            )
            arrays[f"sampled_component__{name}"] = np.stack(
                [entry["sampled_component_losses"][name].numpy() for entry in trajectory]
            ).astype(np.float32)

        # Named for its restart, and resolved against the run directory every time:
        # a second archive must not be placed inside the first one.
        suffix = "" if len(runs) == 1 else f"_run{run_index + 1}"
        archive_path = output_path / f"optimization_trajectory{suffix}.npz"
        np.savez_compressed(archive_path, **cast(dict[str, Any], arrays))
        paths.append(archive_path)
        logger.info(f"Saved optimization trajectory to {archive_path}")
    return paths


def save_sequences(results: dict[str, Any], context: RunOutputContext) -> dict[str, Any]:
    """Save designed sequences to simple text files.

    Candidate files are named for how they are ordered: ``designed_sequence_rank{i}.txt``
    only when ``results["candidate_order"]`` is :data:`CANDIDATE_ORDER_RANK`, and
    ``designed_sequence_sample{i}.txt`` otherwise. A single candidate keeps the plain
    ``designed_sequence.txt`` name.

    Args:
        results: Results dictionary from generate()
        context: Where to write, how the prediction axis is named, and whether to
            report every track the models predict.
    """

    context.output_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving sequences to {context.output_path}...")

    # Convert sequences to strings
    original_seq = _sequences_from_one_hot(results["original_sequences"])[0]
    designed_seqs = _sequences_from_one_hot(results["designed_sequences"])
    n_designed = len(designed_seqs)
    targets_derived_from_model = bool(results.get("targets_derived_from_model", False))
    # Unranked is the honest default: only a generation objective can order candidates.
    candidate_order = results.get("candidate_order", CANDIDATE_ORDER_SAMPLE)
    order_label = candidate_order.capitalize()

    # Save original sequence
    original_path = context.output_path / "original_sequence.txt"
    with open(original_path, "w") as f:
        orig_pred = results["original_predictions"].squeeze().cpu().numpy()
        f.write(f"# Original Sequence (prediction: {orig_pred})\n")
        f.write(original_seq + "\n")

    logger.info(f"Saved original sequence to {original_path}")

    # Save designed sequences (one file per sequence if multiple)
    designed_paths = []
    for i, designed_seq in enumerate(designed_seqs):
        suffix = "" if n_designed == 1 else f"_{candidate_order}{i + 1}"
        designed_path = context.output_path / f"designed_sequence{suffix}.txt"

        with open(designed_path, "w") as f:
            des_pred = (
                results["designed_predictions"][i].cpu().numpy()
                if n_designed > 1
                else results["designed_predictions"].squeeze().cpu().numpy()
            )
            improvements = (
                results["improvements"][i].cpu().numpy()
                if n_designed > 1
                else results["improvements"].squeeze().cpu().numpy()
            )

            f.write(f"# Designed Sequence ({order_label} {i + 1}/{n_designed})\n")
            f.write(f"# Prediction: {des_pred}\n")
            if not targets_derived_from_model:
                target_pred = results["target_predictions"].squeeze().cpu().numpy()
                f.write(f"# Target: {target_pred}\n")
            f.write(f"# Improvement: {improvements}\n")
            f.write(designed_seq + "\n")

        designed_paths.append(designed_path)
        logger.info(f"Saved designed sequence ({order_label} {i + 1}/{n_designed}) to {designed_path}")

    # Save sequence evolution if snapshots available
    if results.get("sequence_snapshots"):
        evolution_path = context.output_path / "sequence_evolution.txt"
        with open(evolution_path, "w") as f:
            f.write("# Sequence Evolution Throughout Optimization\n")
            f.write("# Format: [call_count] [n_edits] [prediction] sequence\n\n")

            for snapshot in results["sequence_snapshots"]:
                seq = _sequences_from_one_hot(snapshot["sequence"])[0]
                f.write(f"[{snapshot['call_count']}] ")
                f.write(f"[edits: {int(snapshot['n_edits'])}] ")
                f.write(f"[pred: {snapshot['prediction']:.4f}] ")
                f.write(seq + "\n")

        logger.info(f"Saved {len(results['sequence_snapshots'])} sequence snapshots to {evolution_path}")

    # Also save as FASTA for convenience
    target_metadata = results.get("target_metadata", [])
    agg_meta = aggregate_target_metadata(target_metadata)
    track_spec = agg_meta["track_spec"]
    track_names_resolved = agg_meta["track_names_resolved"]
    track_indices = agg_meta["prediction_indices"]
    sparsity_mode = agg_meta["sparsity_mode"]
    per_model_track_names = context.per_model_track_names
    all_track_names_flat = [name for names in per_model_track_names for name in names]
    qualified_track_names = context.qualified_track_names
    if qualified_track_names != per_model_track_names:
        all_track_names_flat = [name for names in qualified_track_names for name in names]
        track_names_resolved = [
            qualified_track_names[model_index][track_index]
            for model_index, metadata in enumerate(target_metadata)
            for track_index in metadata["track_indices"]
        ]
        track_spec = {
            qualified_track_names[model_index][track_index]: signal
            for model_index, metadata in enumerate(target_metadata)
            if metadata["signal_values"]
            for track_index, signal in zip(metadata["track_indices"], metadata["signal_values"], strict=True)
        }

    fasta_path = context.output_path / "sequences.fasta"
    with open(fasta_path, "w") as f:
        # Header: all track names from the oracle model
        if all_track_names_flat:
            label = "track names" if targets_derived_from_model else "target names"
            f.write(f">{label}: {', '.join(all_track_names_flat)}\n")

        # What "designed seq i" means for this file: a ranking or a draw order.
        f.write(f">candidate order: {candidate_order}\n")

        # Original sequence
        f.write(">original sequence\n")
        f.write(original_seq + "\n")

        # Write all designed sequences with predictions
        for i, designed_seq in enumerate(designed_seqs):
            des_pred = np.atleast_1d(
                results["designed_predictions"][i].cpu().numpy()
                if n_designed > 1
                else results["designed_predictions"].squeeze().cpu().numpy()
            )

            # Use track-aware header formatting if metadata available
            if track_names_resolved and (track_spec or targets_derived_from_model):
                # Main header with targeted tracks
                if targets_derived_from_model:
                    suffix = " & suppress competing tracks" if sparsity_mode == "zero" else ""
                    names = ", ".join(track_names_resolved)
                    header = f"designed seq {i + 1} | selected tracks: {names}{suffix}"
                else:
                    header = format_fasta_header(
                        seq_id=i + 1,
                        track_spec=track_spec,
                        track_names_resolved=track_names_resolved,
                        sparsity_mode=sparsity_mode,
                    )
                f.write(f">{header}\n")

                # Optimized predictions: actual predictions for targeted tracks
                opt_preds_parts = []
                for j, name in enumerate(track_names_resolved):
                    if track_indices:
                        pred_val = float(des_pred[track_indices[j]])
                    else:
                        pred_val = float(des_pred[j])
                    opt_preds_parts.append(f"{name}: {pred_val:.2f}")
                f.write(f">optimized_predictions: {', '.join(opt_preds_parts)}\n")

                # All predictions (optional, controlled by log_all_predictions)
                if context.log_all_predictions and results.get("all_predictions_designed") is not None:
                    all_preds = results["all_predictions_designed"]
                    all_preds_vec = (
                        all_preds[i].cpu().numpy() if all_preds.shape[0] > 1 else all_preds.squeeze().cpu().numpy()
                    )
                    all_preds_str = ", ".join(f"{v:.2f}" for v in all_preds_vec)
                    f.write(f">all_predictions: {all_preds_str}\n")

                # Edit count
                if results.get("edit_counts") is not None:
                    edit_count = results["edit_counts"][i].item()
                    seq_len = len(designed_seq)
                    edit_pct = 100.0 * edit_count / seq_len
                    f.write(f">edits: {int(edit_count)} ({edit_pct:.1f}% of {seq_len} bp)\n")

            else:
                # Legacy format
                improvements_vec = (
                    results["improvements"][i].cpu() if n_designed > 1 else results["improvements"].squeeze().cpu()
                )
                order_suffix = f" | {candidate_order}={i + 1}/{n_designed}" if n_designed > 1 else ""
                header = f"designed{order_suffix} | prediction={des_pred} | improvement={improvements_vec.numpy()}"
                f.write(f">{header}\n")

            f.write(designed_seq + "\n")

    logger.info(f"Saved FASTA to {fasta_path}")
    trajectory_paths = save_optimization_trajectories(
        results.get("optimization_history"), output_path=context.output_path
    )
    logger.info("Sequence saving complete!")

    return {
        "original": str(original_path),
        "designed": [str(p) for p in designed_paths],
        "fasta": str(fasta_path),
        "trajectory": [str(path) for path in trajectory_paths],
        "evolution": str(context.output_path / "sequence_evolution.txt") if results.get("sequence_snapshots") else None,
    }


def flat_paths(produced: Mapping[str, Any]) -> list[Any]:
    """Every path in a save-paths mapping, whether it holds one or a list."""
    paths: list[Any] = []
    for value in produced.values():
        paths.extend(value if isinstance(value, list | tuple) else [value])
    return [path for path in paths if path]
