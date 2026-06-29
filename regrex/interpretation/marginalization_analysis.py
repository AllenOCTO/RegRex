"""
High-level marginalization analysis for testing motif effects.

Provides orchestration functions for comprehensive motif marginalization experiments,
including multi-motif testing and position-specific analysis.
"""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch

from enhancerdesigner.data.base import BaseSequenceData
from enhancerdesigner.interpretation.tangermeme import marginalize
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def run_marginalization_analysis(
    model: BaseModel,
    seq_data: BaseSequenceData,
    motifs: list[str],
    device: str = "cuda",
    batch_size: int = 32,
    position_testing: dict | None = None,
    output_dir: Path | None = None,
    species: str = "human",
) -> dict[str, dict]:
    """
    Run comprehensive motif marginalization analysis.

    Tests the effect of multiple motifs on model predictions, optionally at
    different positions throughout the sequence.

    Parameters
    ----------
    model
        Model to analyze (must be a BaseModel).
    seq_data
        Encoded sequences as a :class:`~enhancerdesigner.data.base.BaseSequenceData`
        instance. Converted to channels-first one-hot internally.
    motifs
        List of motif sequences to test (e.g., ["GATAA", "CACGTG"]).
    device
        Device to use for inference.
    batch_size
        Batch size for processing.
    position_testing
        Optional dict with keys:
        - "enabled": bool, whether to test at multiple positions
        - "positions": list of dicts with "fraction" and "name" keys
        - "motif_index": int, which motif from the list to use (default: 0)
    output_dir
        Optional directory to save plots and results.
    species
        Species to use for multi-species models (default: 'human').

    Returns
    -------
    dict[str, dict[str, Any]]
        Results keyed by motif sequence. Each inner dict contains keys
        mean_effect, max_effect, predictions_before, predictions_after,
        and optionally position_effects.

    Examples
    --------
    >>> from enhancerdesigner.interpretation import run_marginalization_analysis
    >>> results = run_marginalization_analysis(
    ...     model=my_model,
    ...     seq_data=my_seq_data,
    ...     motifs=["GATAA", "CACGTG", "CANNTG"],
    ...     device="cuda"
    ... )
    >>> gata = results["GATAA"]
    >>> print(f"GATA effect: {gata['mean_effect']:.6f}")
    """
    logger.info("=" * 60)
    logger.info("Running Motif Marginalization Analysis")
    logger.info("=" * 60)

    # Validate motifs contain only recognised bases before any processing.
    # N is allowed — tangermeme encodes it as all-zeros (wildcard position).
    # Other non-ACGTN characters (R, Y, S, W, K, M, B, D, H, V, …) are not
    # supported and will produce incorrect substitutions.
    valid_bases = frozenset("ACGTN")
    for motif in motifs:
        invalid = set(motif.upper()) - valid_bases
        if invalid:
            logger.error("Motif %r contains ambiguous or invalid bases: %s", motif, sorted(invalid))
            raise ValueError(
                f"Motif {motif!r} contains ambiguous or invalid bases: {sorted(invalid)}. "
                "Only A, C, G, T, and N (wildcard) are allowed."
            )

    # Convert to channels-first one-hot (B, 4, L) for tangermeme.
    # The project's internal format is channels-last (B, L, 4) — seq_data.one_hot
    # returns that shape. tangermeme expects channels-first, so we permute here.
    # Our convention encodes padding as [0.25, 0.25, 0.25, 0.25] and N as
    # [0, 0, 0, 0].  tangermeme's substitute() requires strictly one-hot
    # with no unknown characters (every position must sum to exactly 1).
    # Replace padding/N positions with uniformly random one-hot bases so the
    # input is valid; the random background does not affect the marginalization
    # delta (y_after - y_before) because both forward passes see the same
    # background.
    sequences = seq_data.one_hot.permute(0, 2, 1).float().to(device)
    sequences = sequences.round()  # padding [0.25]*4 → [0]*4
    unknown_mask = sequences.sum(dim=1, keepdim=True) == 0  # (B, 1, L)
    if unknown_mask.any():
        # Set unknown positions to 'A' (index 0) for deterministic, reproducible output.
        sequences = sequences.clone()
        sequences = torch.where(unknown_mask.expand_as(sequences), torch.zeros_like(sequences), sequences)
        sequences[:, 0:1, :] = torch.where(unknown_mask, torch.ones_like(sequences[:, 0:1, :]), sequences[:, 0:1, :])

    seq_length = sequences.shape[2]
    results: dict[str, Any] = {}

    # Test each motif at the center of the sequence
    logger.info(f"\nTesting {len(motifs)} motifs at sequence center...")
    center = seq_length // 2

    for motif in motifs:
        logger.info(f"\nMotif: {motif}")

        y_before, y_after = marginalize(
            model=model,
            X=sequences,
            motif=motif,
            start=center,
            device=device,
            batch_size=batch_size,
            species=species,
        )

        # Compute effects
        effect = (y_after - y_before).mean().item()
        max_effect = (y_after - y_before).abs().max().item()

        results[motif] = {
            "mean_effect": effect,
            "max_effect": max_effect,
            "predictions_before": y_before,
            "predictions_after": y_after,
        }

        logger.info(f"  Mean effect: {effect:.6f}")
        logger.info(f"  Max effect: {max_effect:.6f}")

    # Find strongest motif (if any)
    if results:
        best_motif = max(results, key=lambda k: abs(results[k]["mean_effect"]))
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Strongest motif effect: {best_motif}")
        logger.info(f"Mean effect: {results[best_motif]['mean_effect']:.6f}")
        logger.info("=" * 60)
    else:
        logger.info("\nNo motifs to analyze.")

    # Position-specific testing if enabled
    if position_testing and position_testing.get("enabled"):
        logger.info("\n" + "=" * 60)
        logger.info("Testing Motif at Different Positions")
        logger.info("=" * 60)

        # Use specified motif or the first one
        test_motif_idx = position_testing.get("motif_index", 0)
        test_motif = motifs[test_motif_idx]
        logger.info(f"Testing motif: {test_motif}\n")

        position_effects = {}

        for pos_config in position_testing.get("positions", []):
            pos_name = pos_config["name"]
            pos_fraction = pos_config["fraction"]
            pos = int(seq_length * pos_fraction)

            logger.info(f"Position: {pos_name} (fraction={pos_fraction}, pos={pos})")

            y_before, y_after = marginalize(
                model=model,
                X=sequences,
                motif=test_motif,
                start=pos,
                device=device,
                batch_size=batch_size,
                species=species,
            )

            effect = (y_after - y_before).mean().item()
            max_effect = (y_after - y_before).abs().max().item()

            position_effects[pos_name] = {
                "position": pos,
                "fraction": pos_fraction,
                "mean_effect": effect,
                "max_effect": max_effect,
            }

            logger.info(f"  Mean effect: {effect:.6f}")
            logger.info(f"  Max effect: {max_effect:.6f}\n")

        # Store position effects in the test motif's results
        results[test_motif]["position_effects"] = position_effects

        # Create position effect plot if output_dir is provided
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            _plot_position_effects(test_motif, position_effects, output_dir)

    # Save summary if output_dir is provided
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        _save_marginalization_summary(results, output_dir)

    return results


def _plot_position_effects(motif: str, position_effects: dict, output_dir: Path):
    """Create a bar plot of motif effects at different positions."""
    effects = [data["mean_effect"] for data in position_effects.values()]
    names = list(position_effects.keys())

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(names)), effects, color="steelblue", alpha=0.7)

    # Color bars by effect magnitude
    for _i, (bar, effect) in enumerate(zip(bars, effects, strict=True)):
        if effect > 0:
            bar.set_color("forestgreen")
        else:
            bar.set_color("crimson")

    ax.set_xlabel("Position")
    ax.set_ylabel("Mean Effect")
    ax.set_title(f"Marginalization Effect of {motif} at Different Positions")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = output_dir / f"marginalization_position_effects_{motif}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved position effects plot to {plot_path}")


def _save_marginalization_summary(results: dict, output_dir: Path):
    """Save a text summary of marginalization results."""
    summary_path = output_dir / "marginalization_summary.txt"

    with open(summary_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("Motif Marginalization Analysis Summary\n")
        f.write("=" * 60 + "\n\n")

        # Sort by absolute mean effect
        sorted_motifs = sorted(results.keys(), key=lambda k: abs(results[k]["mean_effect"]), reverse=True)

        f.write("Motif Effects (sorted by absolute magnitude):\n")
        f.write("-" * 60 + "\n")
        for motif in sorted_motifs:
            data = results[motif]
            f.write(f"\nMotif: {motif}\n")
            f.write(f"  Mean effect: {data['mean_effect']:.6f}\n")
            f.write(f"  Max effect:  {data['max_effect']:.6f}\n")

            if "position_effects" in data:
                f.write("\n  Position-specific effects:\n")
                for pos_name, pos_data in data["position_effects"].items():
                    f.write(f"    {pos_name}: {pos_data['mean_effect']:.6f}\n")

        f.write("\n" + "=" * 60 + "\n")

    logger.info(f"Saved marginalization summary to {summary_path}")


def compare_motif_effects(
    results: dict[str, dict],
    top_k: int = 10,
    output_dir: Path | None = None,
) -> None:
    """
    Create comparison visualizations of motif effects.

    Parameters
    ----------
    results
        Results dictionary from run_marginalization_analysis.
    top_k
        Number of top motifs to plot.
    output_dir
        Optional directory to save the plot.
    """
    # Sort by absolute effect
    sorted_items = sorted(results.items(), key=lambda x: abs(x[1]["mean_effect"]), reverse=True)
    top_items = sorted_items[:top_k]

    motifs = [item[0] for item in top_items]
    effects = [item[1]["mean_effect"] for item in top_items]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(range(len(motifs)), effects, color="steelblue", alpha=0.7)

    # Color by direction
    for bar, effect in zip(bars, effects, strict=True):
        if effect > 0:
            bar.set_color("forestgreen")
        else:
            bar.set_color("crimson")

    ax.set_yticks(range(len(motifs)))
    ax.set_yticklabels(motifs)
    ax.set_xlabel("Mean Effect on Predictions")
    ax.set_title(f"Top {top_k} Motif Effects (Marginalization Analysis)")
    ax.axvline(x=0, color="black", linestyle="-", linewidth=0.5)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_path = output_dir / "motif_effects_comparison.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved motif comparison plot to {plot_path}")
    else:
        plt.show()
