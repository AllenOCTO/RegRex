"""
High-level marginalization analysis for testing motif effects.

Provides orchestration functions for comprehensive motif marginalization experiments,
including multi-motif testing and position-specific analysis.
"""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from regrex.data.inputs.base import BaseSequenceData
from regrex.interpretation.tangermeme import marginalize
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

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
    different positions throughout the sequence. A motif is always *centred* on the
    position it is tested at, as :func:`~regrex.interpretation.marginalize` does with
    ``start=None``: the sequence midpoint for the main test, and
    ``int(input_length * fraction)`` for position testing, shifted inwards when the
    motif would otherwise run past either end.

    Parameters
    ----------
    model
        Model to analyze (must be a BaseModel).
    seq_data
        Encoded sequences as a [`BaseSequenceData`][regrex.data.inputs.base.BaseSequenceData]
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
        - "positions": list of dicts with "fraction" and "name" keys; the motif is centred
          at ``int(input_length * fraction)``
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
        and optionally position_effects, whose entries record the motif's actual centre
        ``position`` (``start + len(motif) // 2``), its ``start``, the centre that was
        requested (``requested_position``, which differs only when the motif was shifted
        inwards at a sequence end), the ``fraction`` and the effects.

    Examples
    --------
    >>> from regrex.interpretation import run_marginalization_analysis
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

    # tangermeme uses channels-first one-hot (B, 4, L); seq_data.one_hot is channels-last.
    # N and padding stay as encoded; marginalize() validates the rows.
    sequences = seq_data.one_hot.permute(0, 2, 1).float().to(device)
    content_mask = seq_data.content_mask.to(device)

    seq_length = sequences.shape[2]
    results: dict[str, Any] = {}

    # Test each motif centred on the sequence midpoint (marginalize centres when start is None).
    logger.info(f"\nTesting {len(motifs)} motifs centred at the sequence midpoint...")

    for motif in motifs:
        logger.info(f"\nMotif: {motif}")

        y_before, y_after = marginalize(
            model=model,
            X=sequences,
            motif=motif,
            start=None,
            device=device,
            batch_size=batch_size,
            species=species,
            content_mask=content_mask,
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
            start = _centred_start(pos, len(test_motif), seq_length)

            logger.info(f"Position: {pos_name} (fraction={pos_fraction}, centre={pos}, start={start})")

            y_before, y_after = marginalize(
                model=model,
                X=sequences,
                motif=test_motif,
                start=start,
                device=device,
                batch_size=batch_size,
                species=species,
                content_mask=content_mask,
            )

            effect = (y_after - y_before).mean().item()
            max_effect = (y_after - y_before).abs().max().item()

            position_effects[pos_name] = {
                "position": start + len(test_motif) // 2,
                "requested_position": pos,
                "start": start,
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


def _centred_start(centre: int, motif_len: int, seq_length: int) -> int:
    """Start of a motif centred at ``centre``, shifted inwards to stay within the sequence."""
    start = centre - motif_len // 2
    clamped = min(max(start, 0), seq_length - motif_len)
    if clamped != start:
        logger.warning(
            "A %d bp motif centred at %d would run past the sequence; placing it at %d-%d instead.",
            motif_len,
            centre,
            clamped,
            clamped + motif_len,
        )
    return clamped


def _plot_position_effects(motif: str, position_effects: dict, output_dir: Path):
    """Create a bar plot of motif effects at different positions."""
    from regrex.plotting import plot_signed_bars

    effects = [data["mean_effect"] for data in position_effects.values()]
    names = list(position_effects.keys())
    fig = plot_signed_bars(
        np.asarray(effects, dtype=float),
        names,
        value_label="Mean effect",
        axis_label="Position",
        title=f"Marginalization effect of {motif} at different positions",
    )
    plot_path = output_dir / f"marginalization_position_effects_{motif}.png"
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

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
                    f.write(f"    {pos_name} (centre {pos_data['position']}): {pos_data['mean_effect']:.6f}\n")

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

    from regrex.plotting import plot_signed_bars

    fig = plot_signed_bars(
        np.asarray(effects, dtype=float),
        motifs,
        horizontal=True,
        value_label="Mean effect on predictions",
        title=f"Top {top_k} motif effects (marginalization analysis)",
    )

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_path = output_dir / "motif_effects_comparison.png"
        fig.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved motif comparison plot to {plot_path}")
    else:
        plt.show()
