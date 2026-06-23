"""
Genomic region visualization utilities.

Functions for creating multi-panel plots of genomic regions with
model predictions, targets, attributions, genes, and conservation.
"""

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyranges as pr
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
from omegaconf import DictConfig

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


# ENCODE cCRE type colors (matching the ENCODE browser palette)
CCRE_COLORS = {
    "PLS": "#FF0000",  # Promoter-like signature: red
    "pELS": "#FFA500",  # Proximal enhancer-like signature: orange
    "dELS": "#FFCD00",  # Distal enhancer-like signature: yellow
    "CTCF-only": "#00B0F0",  # CTCF-only: blue
    "DNase-H3K4me3": "#FF69B4",  # DNase-H3K4me3: pink
    "CTCF-bound": "#34BAAD",  # CTCF-bound (secondary tag): teal
}
CCRE_DEFAULT_COLOR = "#AAAAAA"


def load_ccres_from_bed(bed_file: str, chrom: str, start: int, end: int) -> list:
    """Load cCRE elements from a BED file overlapping a genomic region.

    Args:
        bed_file: Path to BED file (format: chrom, start, end, id1, id2, types)
        chrom: Chromosome name
        start: Region start (0-based)
        end: Region end (0-based, exclusive)

    Returns:
        List of dicts with keys: start, end, id, types (list of str), primary_type
    """
    # Read BED using positional column names, then filter to region via PyRanges overlap
    df = pd.read_csv(bed_file, sep="\t", comment="#", header=None)
    col_map = {0: "Chromosome", 1: "Start", 2: "End", 3: "id", 4: "_score", 5: "types_raw"}
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    bed_pr = pr.PyRanges(df)
    query = pr.PyRanges(pd.DataFrame({"Chromosome": [chrom], "Start": [start], "End": [end]}))
    region_df = bed_pr.overlap(query).df

    ccres = []
    for _, row in region_df.iterrows():
        types_val = row.get("types_raw")
        types = types_val.split(",") if pd.notna(types_val) and types_val else []
        # Primary type: first non-CTCF-bound type, or CTCF-only/CTCF-bound
        primary = next(
            (t for t in types if t not in ("CTCF-bound",)),
            types[0] if types else "unknown",
        )
        ccres.append(
            {
                "start": int(row["Start"]),
                "end": int(row["End"]),
                "id": str(row.get("id", "")),
                "types": types,
                "primary_type": primary,
            }
        )
    return ccres


def style_track_axis(ax: plt.Axes, show_grid: bool = True) -> None:
    """Apply consistent styling to track axis.

    Args:
        ax: Matplotlib axis object
        show_grid: Whether to show y-axis grid
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(False)
    if show_grid:
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.tick_params(axis="y", labelsize=18)
    ax.tick_params(axis="x", length=0)


def plot_genomic_region(
    chrom: str,
    start: int,
    end: int,
    predictions: np.ndarray,
    targets_full: np.ndarray,
    attributions: np.ndarray,
    genes: list,
    phylop_scores: np.ndarray,
    cfg: DictConfig,
    output_dir: Path,
    cell_type: str = None,
    enhancers: list = None,
    ccre_tracks: list = None,
):
    """Create a comprehensive multi-panel plot of a genomic region.

    Args:
        chrom: Chromosome name
        start: Start position (0-based)
        end: End position (0-based, exclusive)
        predictions: Model predictions, shape (n_bins,) for central region only
        targets_full: Target values from BigWig over full region, shape (n_input_bins,)
        attributions: Attribution scores, shape (seq_length,) - aggregated across nucleotides
        genes: List of gene dictionaries with keys: gene_name, start, end, strand, exons
        phylop_scores: Conservation scores over full region, shape (n_input_bins,)
        cfg: Configuration object
        output_dir: Output directory for saving plots
        cell_type: Cell type name to display (optional)
        enhancers: List of enhancer dictionaries with keys: start, end, gene, celltypes (optional)
        ccre_tracks: List of (label, elements) tuples where elements is a list of cCRE dicts.
            Each entry renders as a separate track row. Example:
            [("All cCREs", all_ccres), ("Immune B/T", immune_ccres)]

    Examples:
        >>> plot_genomic_region(
        ...     "chr1", 1000000, 1196608, predictions, targets, attributions,
        ...     genes, phylop, cfg, output_dir
        ... )
    """
    # Support both config hierarchies:
    # - scripts/interpret_model.py: cfg.analysis.visualization
    # - inference.py: cfg.genomic_region.visualization
    if hasattr(cfg, "analysis") and hasattr(cfg.analysis, "visualization"):
        viz_cfg = cfg.analysis.visualization
    else:
        viz_cfg = cfg.genomic_region.visualization

    # Determine which tracks to show
    tracks_to_show = []
    if viz_cfg.show_target:
        tracks_to_show.append("target")
    if viz_cfg.show_prediction:
        tracks_to_show.append("prediction")
    if viz_cfg.show_attribution and attributions is not None:
        tracks_to_show.append("attribution")
    for _i, (_label, elements) in enumerate(ccre_tracks or []):
        if viz_cfg.get("show_ccres", True) and elements:
            tracks_to_show.append(f"ccres_{_i}")
    if viz_cfg.show_genes and len(genes) > 0:
        tracks_to_show.append("genes")
    if viz_cfg.show_enhancers and enhancers and len(enhancers) > 0:
        tracks_to_show.append("enhancers")
    if viz_cfg.show_phylop and phylop_scores is not None:
        tracks_to_show.append("phylop")

    n_tracks = len(tracks_to_show)
    if n_tracks == 0:
        logger.warning("No tracks to display")
        return

    # Create figure
    fig_height = viz_cfg.figsize_per_track * n_tracks
    fig, axes = plt.subplots(n_tracks, 1, figsize=(viz_cfg.figsize_width, fig_height), sharex=True)

    if n_tracks == 1:
        axes = [axes]

    # Calculate bin positions for plotting
    model_bin_size = cfg.model.get("bin_size", 128)
    n_pred_bins = len(predictions)

    # Model crops edges, so predictions are for central region
    input_length = end - start
    output_length = n_pred_bins * model_bin_size
    edge_crop = (input_length - output_length) // 2
    pred_start = start + edge_crop
    pred_end = end - edge_crop

    logger.info("Coordinate system:")
    logger.info(f"  Full region: {start:,} - {end:,} ({input_length:,} bp)")
    logger.info(f"  Central region: {pred_start:,} - {pred_end:,} ({output_length:,} bp)")
    logger.info(f"  Edge crop: {edge_crop:,} bp on each side")

    # For full input length data (targets_full, phylop): 1536 bins
    n_input_bins = input_length // model_bin_size
    logger.info(f"  Full input bins: {n_input_bins} (each {model_bin_size} bp)")
    logger.info(f"  Prediction bins: {n_pred_bins} (each {model_bin_size} bp)")

    # Create coordinate arrays for different resolutions
    # Use bin centers for plotting (not edges)
    pred_bin_centers = pred_start + (np.arange(n_pred_bins) + 0.5) * model_bin_size
    input_bin_centers = start + (np.arange(n_input_bins) + 0.5) * model_bin_size

    # For attributions (base-pair resolution)
    if attributions is not None:
        attr_positions = np.linspace(start, end, len(attributions))
        logger.info(f"  Attribution positions: {len(attributions)} (bp resolution)")

    logger.info("Data shapes:")
    logger.info(f"  targets_full: {targets_full.shape}")
    logger.info(f"  predictions: {predictions.shape}")
    if attributions is not None:
        logger.info(f"  attributions: {attributions.shape}")
    if phylop_scores is not None:
        logger.info(f"  phylop_scores: {phylop_scores.shape}")

    # Determine x-axis display range: custom region, full input, or output region
    plot_start_override = viz_cfg.get("plot_start", None)
    plot_end_override = viz_cfg.get("plot_end", None)

    if plot_start_override is not None or plot_end_override is not None:
        # Use custom plot region if specified
        display_start = plot_start_override if plot_start_override is not None else start
        display_end = plot_end_override if plot_end_override is not None else end
        logger.info(f"Using custom plot region: {display_start:,} - {display_end:,}")
    else:
        # Fall back to show_flanking_grey logic
        show_flanking = viz_cfg.get("show_flanking_grey", True)
        display_start = start if show_flanking else pred_start
        display_end = end if show_flanking else pred_end

    track_idx = 0

    # Plot target track
    if "target" in tracks_to_show:
        ax = axes[track_idx]
        # Plot target over full input region using bin centers
        ax.fill_between(input_bin_centers, 0, targets_full, color="royalblue", alpha=0.7, linewidth=0)
        ax.set_ylabel("Target", fontsize=24, rotation=0, ha="left", va="center")
        ax.yaxis.set_label_coords(-0.25, 0.5)
        ax.set_ylim(0, np.max(targets_full) * 1.1 if np.max(targets_full) > 0 else 1)
        ax.set_xlim(display_start, display_end)  # Explicit xlim
        style_track_axis(ax)

        # Grey out flanking regions (outside model prediction region)
        # Skip if custom plot region is specified
        if viz_cfg.get("show_flanking_grey", True) and plot_start_override is None and plot_end_override is None:
            ax.axvspan(start, pred_start, alpha=0.3, color="gray", zorder=10)
            ax.axvspan(pred_end, end, alpha=0.3, color="gray", zorder=10)
        track_idx += 1

    # Plot prediction track
    if "prediction" in tracks_to_show:
        ax = axes[track_idx]
        # Predictions only exist in central region, using bin centers
        ax.fill_between(pred_bin_centers, 0, predictions, color="darkorange", alpha=0.7, linewidth=0)
        ax.set_ylabel("Prediction", fontsize=24, rotation=0, ha="left", va="center")
        ax.yaxis.set_label_coords(-0.25, 0.5)
        ax.set_ylim(0, np.max(predictions) * 1.1 if np.max(predictions) > 0 else 1)
        ax.set_xlim(display_start, display_end)  # Explicit xlim
        style_track_axis(ax)

        # Grey out flanking regions (no predictions here)
        # Skip if custom plot region is specified
        if viz_cfg.get("show_flanking_grey", True) and plot_start_override is None and plot_end_override is None:
            ax.axvspan(start, pred_start, alpha=0.3, color="gray", zorder=10)
            ax.axvspan(pred_end, end, alpha=0.3, color="gray", zorder=10)
        track_idx += 1

    # Plot attribution track
    if "attribution" in tracks_to_show:
        ax = axes[track_idx]
        if viz_cfg.attribution_track.plot_type == "line":
            # Plot as line plot of importance scores
            ax.plot(attr_positions, attributions, color=viz_cfg.attribution_track.color, linewidth=0.5, alpha=0.8)
            ax.fill_between(
                attr_positions, 0, attributions, color=viz_cfg.attribution_track.color, alpha=0.3, linewidth=0
            )
            ax.set_ylabel("Contribution\nScore", fontsize=24, rotation=0, ha="left", va="center")
            ax.yaxis.set_label_coords(-0.25, 0.5)
            ax.set_xlim(display_start, display_end)  # Explicit xlim
            ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
            style_track_axis(ax)
        track_idx += 1

    # Plot cCRE tracks (one row per entry in ccre_tracks)
    for _i, (label, elements) in enumerate(ccre_tracks or []):
        if f"ccres_{_i}" not in tracks_to_show:
            continue
        ax = axes[track_idx]
        ax.set_xlim(display_start, display_end)
        ccre_height = 0.6

        for ccre in elements:
            # Skip cCREs that don't overlap with display region
            if ccre["end"] < display_start or ccre["start"] > display_end:
                continue

            cs = max(ccre["start"], display_start)
            ce = min(ccre["end"], display_end)
            if ce <= cs:
                continue
            color = CCRE_COLORS.get(ccre["primary_type"], CCRE_DEFAULT_COLOR)
            rect = mpatches.Rectangle(
                (cs, 0.2),
                ce - cs,
                ccre_height,
                linewidth=0,
                facecolor=color,
                alpha=0.85,
                zorder=2,
            )
            ax.add_patch(rect)

        # Legend
        seen_types = {c["primary_type"] for c in elements}
        legend_handles = [
            mpatches.Patch(facecolor=CCRE_COLORS.get(t, CCRE_DEFAULT_COLOR), label=t) for t in sorted(seen_types)
        ]
        ax.legend(handles=legend_handles, fontsize=10, loc="upper right", ncol=3, framealpha=0.8, edgecolor="none")
        ax.set_ylim(0, 1.5)
        ax.set_ylabel(label, fontsize=24, rotation=0, ha="left", va="center")
        ax.yaxis.set_label_coords(-0.25, 0.5)
        ax.set_yticks([])
        style_track_axis(ax, show_grid=False)
        track_idx += 1

    # Plot gene track
    if "genes" in tracks_to_show:
        ax = axes[track_idx]
        ax.set_xlim(display_start, display_end)  # Explicit xlim
        exon_height = 1.0
        display_width = display_end - display_start
        arrow_width = display_width * 0.01  # Arrow size proportional to displayed region
        y_positions: dict[str, tuple[int, int, float]] = {}  # Track y position for each gene to avoid overlaps

        # Add margin for gene name labels to prevent overlap (10% of displayed region width on each side)
        label_margin = display_width * 0.10
        vertical_spacing = 4.0  # Increased to accommodate taller gene bodies and larger labels above them

        for gene in genes:
            # Skip genes that don't overlap with display region
            if gene["end"] < display_start or gene["start"] > display_end:
                continue

            gene_start = max(gene["start"], display_start)
            gene_end = min(gene["end"], display_end)
            gene_name = gene["gene_name"]
            strand = gene["strand"]
            exons = gene.get("exons", [])

            # Find a y position that doesn't overlap (with label margin)
            # Start from base position to center genes vertically
            base_y = 1.5
            y_pos = base_y
            while True:
                overlaps = False
                for placed_start, placed_end, placed_y in y_positions.values():
                    # Check if on same level and gene bodies (plus label margins) overlap
                    if abs(placed_y - y_pos) < vertical_spacing:
                        gene_start_with_margin = gene_start - label_margin
                        gene_end_with_margin = gene_end + label_margin
                        if not (gene_end_with_margin < placed_start or gene_start_with_margin > placed_end):
                            overlaps = True
                            break
                if not overlaps:
                    break
                y_pos += vertical_spacing

            y_positions[gene_name] = (gene_start, gene_end, y_pos)

            # Draw gene structure
            color = "darkgreen" if strand == "+" else "darkred"

            if exons:
                # Draw intron line spanning the whole gene
                ax.plot([gene_start, gene_end], [y_pos, y_pos], color=color, linewidth=1, alpha=0.5, zorder=1)

                # Draw each exon as a rectangle
                for exon_start, exon_end in exons:
                    # Clip exon to visible region
                    visible_start = max(exon_start, display_start)
                    visible_end = min(exon_end, display_end)

                    if visible_end > visible_start:
                        rect = mpatches.Rectangle(
                            (visible_start, y_pos - exon_height / 2),
                            visible_end - visible_start,
                            exon_height,
                            linewidth=0.5,
                            edgecolor="black",
                            facecolor=color,
                            alpha=0.8,
                            zorder=2,
                        )
                        ax.add_patch(rect)

                # Add directional arrows along the gene
                arrow_spacing = (gene_end - gene_start) / 5  # 5 arrows per gene
                for i in range(5):
                    arrow_x = gene_start + (i + 0.5) * arrow_spacing
                    if display_start <= arrow_x <= display_end:
                        if strand == "+":
                            ax.annotate(
                                "",
                                xy=(arrow_x + arrow_width / 2, y_pos),
                                xytext=(arrow_x - arrow_width / 2, y_pos),
                                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5, "alpha": 0.7},
                                zorder=3,
                            )
                        else:
                            ax.annotate(
                                "",
                                xy=(arrow_x - arrow_width / 2, y_pos),
                                xytext=(arrow_x + arrow_width / 2, y_pos),
                                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5, "alpha": 0.7},
                                zorder=3,
                            )
            else:
                # No exons available, draw simple rectangle with arrow
                rect = mpatches.Rectangle(
                    (gene_start, y_pos - exon_height / 2),
                    gene_end - gene_start,
                    exon_height,
                    linewidth=0.5,
                    edgecolor="black",
                    facecolor=color,
                    alpha=0.6,
                    zorder=2,
                )
                ax.add_patch(rect)

                # Single arrow in the middle
                arrow_x = (gene_start + gene_end) / 2
                if strand == "+":
                    ax.annotate(
                        "",
                        xy=(arrow_x + arrow_width / 2, y_pos),
                        xytext=(arrow_x - arrow_width / 2, y_pos),
                        arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.5, "alpha": 0.9},
                        zorder=3,
                    )
                else:
                    ax.annotate(
                        "",
                        xy=(arrow_x - arrow_width / 2, y_pos),
                        xytext=(arrow_x + arrow_width / 2, y_pos),
                        arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.5, "alpha": 0.9},
                        zorder=3,
                    )

            # Add gene name if enabled
            if viz_cfg.gene_track.show_gene_names:
                display_name = gene_name[: viz_cfg.gene_track.max_gene_name_length]
                gene_center = (gene_start + gene_end) / 2
                # Position text above gene body
                ax.text(
                    gene_center,
                    y_pos + exon_height + 0.3,
                    display_name,
                    fontsize=viz_cfg.gene_track.font_size,
                    ha="center",
                    va="bottom",
                    weight="bold",
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 1.0, "edgecolor": "none"},
                )

        max_y = max([pos[2] for pos in y_positions.values()]) if y_positions else 1.5
        min_y = min([pos[2] for pos in y_positions.values()]) if y_positions else 1.5

        # Center gene bodies vertically with symmetric padding
        # Gene bodies extend ±0.5 from their y position, labels add ~1.3 above
        bottom_of_genes = min_y - 0.5
        top_of_labels = max_y + 1.0 + 0.3  # exon_height + label offset

        # Add symmetric padding to center everything
        total_content_height = top_of_labels - bottom_of_genes
        padding = total_content_height * 0.15  # 15% padding on each side

        ax.set_ylim(bottom_of_genes - padding, top_of_labels + padding)
        ax.set_ylabel("Genes", fontsize=24, rotation=0, ha="left", va="center")
        ax.yaxis.set_label_coords(-0.25, 0.5)
        ax.set_yticks([])
        style_track_axis(ax, show_grid=False)
        track_idx += 1

    # Plot enhancer track
    if "enhancers" in tracks_to_show:
        ax = axes[track_idx]
        ax.set_xlim(display_start, display_end)  # Explicit xlim
        enh_height = 0.4
        y_positions = {}  # Track y position for each enhancer to avoid overlaps

        # Sort enhancers by start position for better layout
        enhancers_sorted = sorted(enhancers, key=lambda x: x["start"])

        for enh in enhancers_sorted:
            # Skip enhancers that don't overlap with display region
            if enh["end"] < display_start or enh["start"] > display_end:
                continue

            enh_start = max(enh["start"], display_start)
            enh_end = min(enh["end"], display_end)
            enh_gene = enh["gene"]

            # Find a y position that doesn't overlap (with small margin for spacing)
            margin = 100  # bp margin to prevent visual overlap
            y_pos = 0
            max_iterations = 100
            iteration = 0

            while iteration < max_iterations:
                overlaps = False
                for _other_id, (placed_start, placed_end, placed_y) in y_positions.items():
                    if placed_y == y_pos:
                        # Check if regions overlap (with margin)
                        if not (enh_end + margin < placed_start or enh_start > placed_end + margin):
                            overlaps = True
                            break
                if not overlaps:
                    break
                y_pos += 1
                iteration += 1

            enh_id = f"{enh_start}_{enh_end}_{enh_gene}"
            y_positions[enh_id] = (enh_start, enh_end, y_pos)

            # Draw enhancer rectangle
            rect = mpatches.Rectangle(
                (enh_start, y_pos - enh_height / 2),
                enh_end - enh_start,
                enh_height,
                linewidth=0.5,
                edgecolor="black",
                facecolor="orange",
                alpha=0.7,
                zorder=2,
            )
            ax.add_patch(rect)

            # Add gene name label
            enh_center = (enh_start + enh_end) / 2
            ax.text(enh_center, y_pos, enh_gene, fontsize=9, ha="center", va="center", weight="bold", color="black")

        max_y = max([pos[2] for pos in y_positions.values()]) if y_positions else 0
        ax.set_ylim(-0.5, max_y + 1.5)
        ax.set_ylabel("Enhancers", fontsize=24, rotation=0, ha="left", va="center")
        ax.yaxis.set_label_coords(-0.25, 0.5)
        ax.set_yticks([])
        style_track_axis(ax, show_grid=False)
        track_idx += 1

    # Plot PhyloP conservation
    if "phylop" in tracks_to_show:
        ax = axes[track_idx]
        # PhyloP should span full input region (like attributions)
        ax.fill_between(input_bin_centers, 0, phylop_scores, color="green", alpha=0.5, linewidth=0)
        ax.plot(input_bin_centers, phylop_scores, color="darkgreen", linewidth=0.5, alpha=0.8)
        ax.set_ylabel("PhyloP\nConservation", fontsize=24, rotation=0, ha="left", va="center")
        ax.yaxis.set_label_coords(-0.25, 0.5)
        ax.set_xlim(display_start, display_end)  # Explicit xlim
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
        style_track_axis(ax)
        track_idx += 1

    # Set x-axis label on bottom track
    axes[-1].set_xlabel(f"{chrom} Position (bp)", fontsize=20)
    axes[-1].tick_params(axis="x", labelsize=18)
    axes[-1].set_xlim(display_start, display_end)

    # Format x-axis tick labels with M/k suffixes instead of scientific notation
    from matplotlib.ticker import FuncFormatter

    def format_tick(x, pos):
        if x >= 1_000_000:
            return f"{x / 1_000_000:.2f}M".rstrip("0").rstrip(".")
        elif x >= 1_000:
            return f"{x / 1_000:.1f}k".rstrip("0").rstrip(".")
        else:
            return f"{int(x)}"

    axes[-1].xaxis.set_major_formatter(FuncFormatter(format_tick))

    # Add main title
    def format_coord(pos):
        """Format genomic coordinate with 'k' suffix for thousands."""
        if pos >= 1_000_000:
            return f"{pos / 1_000_000:.2f}M".rstrip("0").rstrip(".")
        elif pos >= 1_000:
            return f"{pos / 1_000:.1f}k".rstrip("0").rstrip(".")
        else:
            return str(int(pos))

    show_input = viz_cfg.get("show_input_region", True)
    plot_start_override = viz_cfg.get("plot_start", None)
    plot_end_override = viz_cfg.get("plot_end", None)

    if show_input:
        input_region_str = f"Input region: {chrom}:{format_coord(start)}-{format_coord(end)}"
    output_region_str = f"Output region: {chrom}:{format_coord(pred_start)}-{format_coord(pred_end)}"

    # If custom plot region is specified, show it
    if plot_start_override is not None or plot_end_override is not None:
        plot_region_str = f"Plot region: {chrom}:{format_coord(display_start)}-{format_coord(display_end)}"

    if cell_type:
        # Auto-pluralize cell type name if not already plural
        if not cell_type.endswith("s"):
            title = f"{cell_type}s"
        else:
            title = cell_type
    else:
        if plot_start_override is not None or plot_end_override is not None:
            # Show custom plot region
            title = plot_region_str
        elif show_input:
            title = f"{input_region_str}\n{output_region_str}"
        else:
            title = output_region_str

    fig.suptitle(title, fontsize=28, y=0.995, weight="bold")

    plt.tight_layout()

    # Add continuous vertical lines across all panels to indicate model prediction region
    # These are drawn after tight_layout to span the full figure height
    # Skip if custom plot region is specified
    if viz_cfg.get("show_flanking_grey", True) and plot_start_override is None and plot_end_override is None:
        # Convert genomic positions to figure coordinates
        # Use the bottom axis to convert x position, then span full figure height
        x_pred_start_data = pred_start
        x_pred_end_data = pred_end

        # Transform from data coordinates to figure coordinates
        # For x: use data coordinates from axes[0]
        # For y: span from 0 to 1 in figure coordinates
        trans_x_data_to_fig = axes[0].transData.transform
        trans_fig = fig.transFigure.inverted().transform

        # Get x position in figure coordinates
        x_start_fig = trans_fig(trans_x_data_to_fig([[x_pred_start_data, 0]]))[0][0]
        x_end_fig = trans_fig(trans_x_data_to_fig([[x_pred_end_data, 0]]))[0][0]

        # Draw lines spanning full figure height
        line1 = Line2D(
            [x_start_fig, x_start_fig],
            [0.05, 0.92],
            transform=fig.transFigure,
            color="black",
            linestyle="--",
            linewidth=1.5,
            alpha=0.6,
            zorder=10,
        )
        line2 = Line2D(
            [x_end_fig, x_end_fig],
            [0.05, 0.92],
            transform=fig.transFigure,
            color="black",
            linestyle="--",
            linewidth=1.5,
            alpha=0.6,
            zorder=10,
        )

        fig.add_artist(line1)
        fig.add_artist(line2)

    # Save figure
    output_path = output_dir / viz_cfg.output_file
    plt.savefig(output_path, dpi=viz_cfg.dpi, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved genomic region plot to {output_path}")


def plot_variant_effect(
    chrom: str,
    window_start: int,
    window_end: int,
    var_pos: int,
    ref_base: str,
    alt_allele: str,
    wt_bins: np.ndarray,
    alt_bins: np.ndarray,
    bin_size: int,
    model_bin_size: int | None = None,
    title: str = "",
    genes: list | None = None,
    phylop_scores: np.ndarray | None = None,
    ccre_tracks: list | None = None,
    enhancers: list | None = None,
    figsize_width: float = 11.2,
    figsize_per_track: float = 2.25,
    dpi: int = 150,
    plot_start: int | None = None,
    plot_end: int | None = None,
) -> plt.Figure:
    """Create a multi-panel variant effect plot with WT and ALT prediction tracks.

    Produces a figure with the following tracks (annotation tracks only shown when
    data is provided):

    1. WT (ref) predicted activity
    2. ALT (risk) predicted activity
    3. Δ = ALT − WT
    4. Genes (optional)
    5. PhyloP conservation (optional)
    6. cCRE tracks (optional, one per entry in *ccre_tracks*)
    7. Enhancers (optional)

    A bold red tick mark on the x-axis of the bottom track marks the variant position.

    Parameters
    ----------
    chrom
        Chromosome name (for x-axis label).
    window_start, window_end
        Genomic coordinates of the sequence window (0-based, half-open).
    var_pos
        Variant position (0-based, within the window).
    ref_base
        Reference base character.
    alt_allele
        Alternate (risk) allele character.
    wt_bins
        WT model output, shape ``(n_bins,)``.
    alt_bins
        ALT model output, same shape as *wt_bins*.
    bin_size
        Genomic bp per output bin (used for WT/ALT/delta track x-axis).
    model_bin_size
        Genomic bp per input bin used for annotation tracks (PhyloP).  When
        ``None``, falls back to *bin_size*.
    title
        Figure title.
    genes, phylop_scores, ccre_tracks, enhancers
        Optional annotation data — same format as :func:`plot_genomic_region`.
    figsize_width
        Figure width in inches.
    figsize_per_track
        Height in inches per track row.
    dpi
        Figure DPI.
    plot_start, plot_end
        Optional custom plot region (genomic coordinates). If specified, zooms
        the x-axis to this subset of the sequence window. When ``None``, shows
        the full window.

    Returns
    -------
    matplotlib.figure.Figure
    """
    delta_bins = alt_bins - wt_bins
    n_bins = len(wt_bins)
    bin_centers = window_start + (np.arange(n_bins) + 0.5) * bin_size
    var_genomic = window_start + var_pos  # genomic coordinate of variant
    _model_bin_size = model_bin_size if model_bin_size is not None else bin_size

    # Y-axis label positioning (horizontal labels on left side)
    ylabel_x_coord = -0.48

    # Determine x-axis display range: custom region or full window
    display_start = plot_start if plot_start is not None else window_start
    display_end = plot_end if plot_end is not None else window_end

    # Build track list
    tracks: list[str] = ["wt", "alt", "delta"]
    if genes:
        tracks.append("genes")
    for i, (_, elems) in enumerate(ccre_tracks or []):
        if elems:
            tracks.append(f"ccres_{i}")
    if enhancers:
        tracks.append("enhancers")
    if phylop_scores is not None:
        tracks.append("phylop")

    n_tracks = len(tracks)
    fig, axes = plt.subplots(
        n_tracks,
        1,
        figsize=(figsize_width, figsize_per_track * n_tracks),
        sharex=True,
    )
    if n_tracks == 1:
        axes = [axes]

    y_max = max(np.max(np.abs(wt_bins)), np.max(np.abs(alt_bins)), 1e-9) * 1.15

    for ax_i, track_name in enumerate(tracks):
        ax = axes[ax_i]

        if track_name == "wt":
            ax.fill_between(bin_centers, 0, wt_bins, color="steelblue", alpha=0.75, linewidth=0)
            ax.plot(bin_centers, wt_bins, color="steelblue", linewidth=0.6)
            ax.set_ylabel(f"WT (ref {ref_base})", fontsize=24, rotation=0, ha="left", va="center")
            ax.yaxis.set_label_coords(ylabel_x_coord, 0.5)
            ax.set_ylim(0, y_max)

        elif track_name == "alt":
            ax.fill_between(bin_centers, 0, alt_bins, color="firebrick", alpha=0.75, linewidth=0)
            ax.plot(bin_centers, alt_bins, color="firebrick", linewidth=0.6)
            ax.set_ylabel(f"ALT ({alt_allele})", fontsize=24, rotation=0, ha="left", va="center")
            ax.yaxis.set_label_coords(ylabel_x_coord, 0.5)
            ax.set_ylim(0, y_max)

        elif track_name == "delta":
            ax.fill_between(
                bin_centers,
                delta_bins,
                0,
                where=delta_bins >= 0,
                color="firebrick",
                alpha=0.65,
                linewidth=0,
                label="ALT > WT",
            )
            ax.fill_between(
                bin_centers,
                delta_bins,
                0,
                where=delta_bins < 0,
                color="steelblue",
                alpha=0.65,
                linewidth=0,
                label="ALT < WT",
            )
            ax.axhline(0, color="black", linewidth=0.5)
            ax.set_ylabel("Δ (ALT−WT)", fontsize=24, rotation=0, ha="left", va="center")
            ax.yaxis.set_label_coords(ylabel_x_coord, 0.5)
            ax.legend(fontsize=10, frameon=False, loc="upper right")

        elif track_name == "genes":
            _draw_gene_track(ax, genes, display_start, display_end)

        elif track_name == "phylop":
            input_bin_centers = window_start + (np.arange(len(phylop_scores)) + 0.5) * _model_bin_size
            ax.fill_between(input_bin_centers, 0, phylop_scores, color="green", alpha=0.5, linewidth=0)
            ax.plot(input_bin_centers, phylop_scores, color="darkgreen", linewidth=0.4, alpha=0.8)
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
            ax.set_ylabel("PhyloP", fontsize=24, rotation=0, ha="left", va="center")
            ax.yaxis.set_label_coords(ylabel_x_coord, 0.5)

        elif track_name.startswith("ccres_"):
            idx = int(track_name.split("_")[1])
            label, elems = ccre_tracks[idx]
            _draw_ccre_track(ax, elems, display_start, display_end, label)

        elif track_name == "enhancers":
            _draw_enhancer_track(ax, enhancers, display_start, display_end)

        # Draw a bold red tick mark on the three signal tracks only
        if track_name in ("wt", "alt", "delta"):
            trans = blended_transform_factory(ax.transData, ax.transAxes)
            ax.plot(
                [var_genomic, var_genomic],
                [0, -0.045],
                color="firebrick",
                linewidth=2,
                transform=trans,
                clip_on=False,
                zorder=10,
            )
            # Show the position label only on the delta track
            if track_name == "delta":
                ax.text(
                    var_genomic,
                    -0.09,
                    f"{var_genomic:,}",
                    transform=trans,
                    color="firebrick",
                    fontsize=12,
                    fontweight="bold",
                    ha="center",
                    va="top",
                    clip_on=False,
                )

        ax.set_xlim(display_start, display_end)
        style_track_axis(
            ax, show_grid=(track_name not in ("genes", "enhancers") and not track_name.startswith("ccres_"))
        )

    axes[-1].set_xlabel(f"{chrom} position (bp)", fontsize=20)
    axes[-1].tick_params(axis="x", labelsize=18)

    # Reduce tick density for cleaner appearance
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))

    # Format x-axis tick labels with M/k suffixes and 3 significant figures
    def format_coord(x, pos):
        if x >= 1_000_000:
            # Format with M suffix, 3 significant figures
            val = x / 1_000_000
            if val >= 100:
                return f"{val:.0f}M"  # e.g., 123M
            elif val >= 10:
                return f"{val:.1f}M"  # e.g., 12.3M
            else:
                return f"{val:.2f}M"  # e.g., 2.30M
        elif x >= 1_000:
            # Format with k suffix, 3 significant figures
            val = x / 1_000
            if val >= 100:
                return f"{val:.0f}k"  # e.g., 123k
            elif val >= 10:
                return f"{val:.1f}k"  # e.g., 12.3k
            else:
                return f"{val:.2f}k"  # e.g., 2.30k
        else:
            return f"{int(x)}"

    axes[-1].xaxis.set_major_formatter(FuncFormatter(format_coord))

    # Use manual layout instead of tight_layout for better control
    # Left margin accommodates horizontal y-axis labels
    fig.subplots_adjust(left=0.25, right=0.95, top=0.85, bottom=0.08, hspace=0.3)

    if title:
        fig.suptitle(title, fontsize=24, weight="bold", linespacing=1.3)

    return fig


# ---------------------------------------------------------------------------
# Internal helpers shared by plot_variant_effect
# ---------------------------------------------------------------------------


def _draw_gene_track(ax: plt.Axes, genes: list, start: int, end: int) -> None:
    exon_height = 1.0
    arrow_width = (end - start) * 0.01
    display_width = end - start
    label_margin = display_width * 0.10
    vertical_spacing = 4.0
    y_positions: dict = {}

    for gene in genes:
        # Skip genes that don't overlap with display region
        if gene["end"] < start or gene["start"] > end:
            continue

        gene_start = max(gene["start"], start)
        gene_end = min(gene["end"], end)
        gene_name = gene["gene_name"]
        strand = gene["strand"]
        exons = gene.get("exons", [])

        base_y = 1.5
        y_pos = base_y
        while True:
            overlaps = False
            for placed_start, placed_end, placed_y in y_positions.values():
                if abs(placed_y - y_pos) < vertical_spacing:
                    gene_start_with_margin = gene_start - label_margin
                    gene_end_with_margin = gene_end + label_margin
                    if not (gene_end_with_margin < placed_start or gene_start_with_margin > placed_end):
                        overlaps = True
                        break
            if not overlaps:
                break
            y_pos += vertical_spacing
        y_positions[gene_name] = (gene_start, gene_end, y_pos)

        color = "darkgreen" if strand == "+" else "darkred"
        ax.plot([gene_start, gene_end], [y_pos, y_pos], color=color, linewidth=1, alpha=0.5, zorder=1)

        for ex_s, ex_e in exons:
            vs, ve = max(ex_s, start), min(ex_e, end)
            if ve > vs:
                ax.add_patch(
                    mpatches.Rectangle(
                        (vs, y_pos - exon_height / 2),
                        ve - vs,
                        exon_height,
                        linewidth=0.5,
                        edgecolor="black",
                        facecolor=color,
                        alpha=0.8,
                        zorder=2,
                    )
                )

        ax.text(
            (gene_start + gene_end) / 2,
            y_pos + exon_height + 0.3,
            gene_name[:20],
            fontsize=16,
            ha="center",
            va="bottom",
            weight="bold",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 1.0, "edgecolor": "none"},
        )

        for i in range(5):
            ax_pos = gene_start + (i + 0.5) * (gene_end - gene_start) / 5
            if start <= ax_pos <= end:
                ax.annotate(
                    "",
                    xy=(ax_pos + (arrow_width / 2 if strand == "+" else -arrow_width / 2), y_pos),
                    xytext=(ax_pos - (arrow_width / 2 if strand == "+" else -arrow_width / 2), y_pos),
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2, "alpha": 0.6},
                    zorder=3,
                )

    max_y = max((p[2] for p in y_positions.values()), default=1.5)
    min_y = min((p[2] for p in y_positions.values()), default=1.5)
    bottom_of_genes = min_y - 0.5
    top_of_labels = max_y + 1.0 + 0.3
    total_content_height = top_of_labels - bottom_of_genes
    padding = total_content_height * 0.15
    ax.set_ylim(bottom_of_genes - padding, top_of_labels + padding)
    ax.set_ylabel("Genes", fontsize=24, rotation=0, ha="left", va="center")
    ax.yaxis.set_label_coords(-0.48, 0.5)
    ax.set_yticks([])


def _draw_ccre_track(ax: plt.Axes, elements: list, start: int, end: int, label: str) -> None:
    ccre_height = 0.6
    for ccre in elements:
        cs, ce = max(ccre["start"], start), min(ccre["end"], end)
        if ce <= cs:
            continue
        color = CCRE_COLORS.get(ccre["primary_type"], CCRE_DEFAULT_COLOR)
        ax.add_patch(
            mpatches.Rectangle(
                (cs, 0.2),
                ce - cs,
                ccre_height,
                linewidth=0,
                facecolor=color,
                alpha=0.85,
                zorder=2,
            )
        )
    seen = {c["primary_type"] for c in elements}
    handles = [mpatches.Patch(facecolor=CCRE_COLORS.get(t, CCRE_DEFAULT_COLOR), label=t) for t in sorted(seen)]
    ax.legend(handles=handles, fontsize=10, loc="upper right", ncol=3, framealpha=0.8, edgecolor="none")
    ax.set_ylim(0, 1.5)
    ax.set_ylabel(label, fontsize=24, rotation=0, ha="left", va="center")
    ax.yaxis.set_label_coords(-0.48, 0.5)
    ax.set_yticks([])


def _draw_enhancer_track(ax: plt.Axes, enhancers: list, start: int, end: int) -> None:
    enh_height = 0.4
    y_positions: dict = {}
    for enh in sorted(enhancers, key=lambda x: x["start"]):
        es, ee = max(enh["start"], start), min(enh["end"], end)
        y_pos = 0
        while any(py == y_pos and not (ee + 100 < ps or es > pe + 100) for ps, pe, py in y_positions.values()):
            y_pos += 1
        y_positions[f"{es}_{ee}"] = (es, ee, y_pos)
        ax.add_patch(
            mpatches.Rectangle(
                (es, y_pos - enh_height / 2),
                ee - es,
                enh_height,
                linewidth=0.5,
                edgecolor="black",
                facecolor="orange",
                alpha=0.7,
                zorder=2,
            )
        )
        ax.text(
            (es + ee) / 2,
            y_pos,
            enh.get("gene", ""),
            fontsize=9,
            ha="center",
            va="center",
            weight="bold",
            color="black",
        )
    max_y = max((p[2] for p in y_positions.values()), default=0)
    ax.set_ylim(-0.5, max_y + 1.5)
    ax.set_ylabel("Enhancers", fontsize=24, rotation=0, ha="left", va="center")
    ax.yaxis.set_label_coords(-0.48, 0.5)
    ax.set_yticks([])
