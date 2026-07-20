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

from regrex.utils.logger import setup_logger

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


# ---------------------------------------------------------------------------
# Private helpers for plot_genomic_region
# ---------------------------------------------------------------------------


def _determine_tracks(
    viz_cfg,
    attributions: np.ndarray | None,
    ccre_tracks: list | None,
    genes: list,
    enhancers: list | None,
    phylop_scores: np.ndarray | None,
) -> list[str]:
    """Build the ordered list of track names to render based on config and available data."""
    tracks = []
    if viz_cfg.show_target:
        tracks.append("target")
    if viz_cfg.show_prediction:
        tracks.append("prediction")
    if viz_cfg.show_attribution and attributions is not None:
        tracks.append("attribution")
    for i, (_, elements) in enumerate(ccre_tracks or []):
        if viz_cfg.get("show_ccres", True) and elements:
            tracks.append(f"ccres_{i}")
    if viz_cfg.show_genes and len(genes) > 0:
        tracks.append("genes")
    if viz_cfg.show_enhancers and enhancers and len(enhancers) > 0:
        tracks.append("enhancers")
    if viz_cfg.show_phylop and phylop_scores is not None:
        tracks.append("phylop")
    return tracks


def _compute_coordinates(
    start: int,
    end: int,
    model_bin_size: int,
    predictions: np.ndarray,
    attributions: np.ndarray | None,
) -> dict:
    """Compute binned coordinate arrays for a genomic region plot.

    Returns:
        Dict with keys: pred_start, pred_end, pred_bin_centers, input_bin_centers, attr_positions.
    """
    input_length = end - start
    n_pred_bins = len(predictions)
    output_length = n_pred_bins * model_bin_size
    edge_crop = (input_length - output_length) // 2
    pred_start = start + edge_crop
    pred_end = end - edge_crop
    n_input_bins = input_length // model_bin_size

    logger.info("Coordinate system:")
    logger.info(f"  Full region: {start:,} - {end:,} ({input_length:,} bp)")
    logger.info(f"  Central region: {pred_start:,} - {pred_end:,} ({output_length:,} bp)")
    logger.info(f"  Edge crop: {edge_crop:,} bp on each side")
    logger.info(f"  Full input bins: {n_input_bins} (each {model_bin_size} bp)")
    logger.info(f"  Prediction bins: {n_pred_bins} (each {model_bin_size} bp)")

    pred_bin_centers = pred_start + (np.arange(n_pred_bins) + 0.5) * model_bin_size
    input_bin_centers = start + (np.arange(n_input_bins) + 0.5) * model_bin_size
    attr_positions = None
    if attributions is not None:
        attr_positions = np.linspace(start, end, len(attributions))
        logger.info(f"  Attribution positions: {len(attributions)} (bp resolution)")

    return {
        "pred_start": pred_start,
        "pred_end": pred_end,
        "pred_bin_centers": pred_bin_centers,
        "input_bin_centers": input_bin_centers,
        "attr_positions": attr_positions,
    }


def _compute_display_range(
    start: int,
    end: int,
    pred_start: int,
    pred_end: int,
    viz_cfg,
) -> tuple[int, int]:
    """Determine x-axis display range: custom region, full input, or output region."""
    plot_start_override = viz_cfg.get("plot_start", None)
    plot_end_override = viz_cfg.get("plot_end", None)
    if plot_start_override is not None or plot_end_override is not None:
        display_start = plot_start_override if plot_start_override is not None else start
        display_end = plot_end_override if plot_end_override is not None else end
        logger.info(f"Using custom plot region: {display_start:,} - {display_end:,}")
        return display_start, display_end
    show_flanking = viz_cfg.get("show_flanking_grey", True)
    return (start, end) if show_flanking else (pred_start, pred_end)


def _draw_target_track(
    ax: plt.Axes,
    input_bin_centers: np.ndarray,
    targets_full: np.ndarray,
    pred_start: int,
    pred_end: int,
    start: int,
    end: int,
    display_start: int,
    display_end: int,
    viz_cfg,
) -> None:
    """Draw the target signal track, greying out flanking regions when configured."""
    ax.fill_between(input_bin_centers, 0, targets_full, color="royalblue", alpha=0.7, linewidth=0)
    ax.set_ylabel("Target", fontsize=24, rotation=0, ha="left", va="center")
    ax.yaxis.set_label_coords(-0.25, 0.5)
    ax.set_ylim(0, np.max(targets_full) * 1.1 if np.max(targets_full) > 0 else 1)
    ax.set_xlim(display_start, display_end)
    style_track_axis(ax)
    if (
        viz_cfg.get("show_flanking_grey", True)
        and viz_cfg.get("plot_start", None) is None
        and viz_cfg.get("plot_end", None) is None
    ):
        ax.axvspan(start, pred_start, alpha=0.3, color="gray", zorder=10)
        ax.axvspan(pred_end, end, alpha=0.3, color="gray", zorder=10)


def _draw_prediction_track(
    ax: plt.Axes,
    pred_bin_centers: np.ndarray,
    predictions: np.ndarray,
    pred_start: int,
    pred_end: int,
    start: int,
    end: int,
    display_start: int,
    display_end: int,
    viz_cfg,
) -> None:
    """Draw the model prediction signal track, greying out flanking regions when configured."""
    ax.fill_between(pred_bin_centers, 0, predictions, color="darkorange", alpha=0.7, linewidth=0)
    ax.set_ylabel("Prediction", fontsize=24, rotation=0, ha="left", va="center")
    ax.yaxis.set_label_coords(-0.25, 0.5)
    ax.set_ylim(0, np.max(predictions) * 1.1 if np.max(predictions) > 0 else 1)
    ax.set_xlim(display_start, display_end)
    style_track_axis(ax)
    if (
        viz_cfg.get("show_flanking_grey", True)
        and viz_cfg.get("plot_start", None) is None
        and viz_cfg.get("plot_end", None) is None
    ):
        ax.axvspan(start, pred_start, alpha=0.3, color="gray", zorder=10)
        ax.axvspan(pred_end, end, alpha=0.3, color="gray", zorder=10)


def _draw_attribution_track(
    ax: plt.Axes,
    attr_positions: np.ndarray,
    attributions: np.ndarray,
    display_start: int,
    display_end: int,
    viz_cfg,
) -> None:
    """Draw the per-base attribution/contribution score track."""
    if viz_cfg.attribution_track.plot_type == "line":
        ax.plot(attr_positions, attributions, color=viz_cfg.attribution_track.color, linewidth=0.5, alpha=0.8)
        ax.fill_between(attr_positions, 0, attributions, color=viz_cfg.attribution_track.color, alpha=0.3, linewidth=0)
        ax.set_ylabel("Contribution\nScore", fontsize=24, rotation=0, ha="left", va="center")
        ax.yaxis.set_label_coords(-0.25, 0.5)
        ax.set_xlim(display_start, display_end)
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
        style_track_axis(ax)


def _draw_genomic_gene_track(
    ax: plt.Axes,
    genes: list,
    display_start: int,
    display_end: int,
    viz_cfg,
) -> None:
    """Draw gene annotation track with exon/intron structure, directional arrows, and labels."""
    ax.set_xlim(display_start, display_end)
    exon_height = 1.0
    display_width = display_end - display_start
    arrow_width = display_width * 0.01
    label_margin = display_width * 0.10
    vertical_spacing = 4.0
    y_positions: dict[str, tuple[int, int, float]] = {}

    for gene in genes:
        if gene["end"] < display_start or gene["start"] > display_end:
            continue

        gene_start = max(gene["start"], display_start)
        gene_end = min(gene["end"], display_end)
        gene_name = gene["gene_name"]
        strand = gene["strand"]
        exons = gene.get("exons", [])

        y_pos = 1.5
        while True:
            overlaps = any(
                abs(placed_y - y_pos) < vertical_spacing
                and not (gene_end + label_margin < placed_start or gene_start - label_margin > placed_end)
                for placed_start, placed_end, placed_y in y_positions.values()
            )
            if not overlaps:
                break
            y_pos += vertical_spacing
        y_positions[gene_name] = (gene_start, gene_end, y_pos)

        color = "darkgreen" if strand == "+" else "darkred"

        if exons:
            ax.plot([gene_start, gene_end], [y_pos, y_pos], color=color, linewidth=1, alpha=0.5, zorder=1)
            for exon_start, exon_end in exons:
                vs, ve = max(exon_start, display_start), min(exon_end, display_end)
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
            arrow_spacing = (gene_end - gene_start) / 5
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
            ax.add_patch(
                mpatches.Rectangle(
                    (gene_start, y_pos - exon_height / 2),
                    gene_end - gene_start,
                    exon_height,
                    linewidth=0.5,
                    edgecolor="black",
                    facecolor=color,
                    alpha=0.6,
                    zorder=2,
                )
            )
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

        if viz_cfg.gene_track.show_gene_names:
            ax.text(
                (gene_start + gene_end) / 2,
                y_pos + exon_height + 0.3,
                gene_name[: viz_cfg.gene_track.max_gene_name_length],
                fontsize=viz_cfg.gene_track.font_size,
                ha="center",
                va="bottom",
                weight="bold",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 1.0, "edgecolor": "none"},
            )

    max_y = max([pos[2] for pos in y_positions.values()]) if y_positions else 1.5
    min_y = min([pos[2] for pos in y_positions.values()]) if y_positions else 1.5
    bottom_of_genes = min_y - 0.5
    top_of_labels = max_y + 1.0 + 0.3
    total_content_height = top_of_labels - bottom_of_genes
    padding = total_content_height * 0.15
    ax.set_ylim(bottom_of_genes - padding, top_of_labels + padding)
    ax.set_ylabel("Genes", fontsize=24, rotation=0, ha="left", va="center")
    ax.yaxis.set_label_coords(-0.25, 0.5)
    ax.set_yticks([])
    style_track_axis(ax, show_grid=False)


def _draw_phylop_track(
    ax: plt.Axes,
    bin_centers: np.ndarray,
    phylop_scores: np.ndarray,
    display_start: int,
    display_end: int,
) -> None:
    """Draw the PhyloP conservation score track."""
    ax.fill_between(bin_centers, 0, phylop_scores, color="green", alpha=0.5, linewidth=0)
    ax.plot(bin_centers, phylop_scores, color="darkgreen", linewidth=0.5, alpha=0.8)
    ax.set_ylabel("PhyloP\nConservation", fontsize=24, rotation=0, ha="left", va="center")
    ax.yaxis.set_label_coords(-0.25, 0.5)
    ax.set_xlim(display_start, display_end)
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
    style_track_axis(ax)


def _format_x_axis(axes: list[plt.Axes], chrom: str) -> None:
    """Apply genomic-coordinate x-axis label and M/k tick formatting to the bottom axis."""
    from matplotlib.ticker import FuncFormatter

    def _fmt_tick(x, pos):
        if x >= 1_000_000:
            return f"{x / 1_000_000:.2f}M".rstrip("0").rstrip(".")
        elif x >= 1_000:
            return f"{x / 1_000:.1f}k".rstrip("0").rstrip(".")
        return f"{int(x)}"

    axes[-1].set_xlabel(f"{chrom} Position (bp)", fontsize=20)
    axes[-1].tick_params(axis="x", labelsize=18)
    axes[-1].xaxis.set_major_formatter(FuncFormatter(_fmt_tick))


def _format_genomic_title(
    chrom: str,
    start: int,
    end: int,
    pred_start: int,
    pred_end: int,
    cell_type: str | None,
    display_start: int,
    display_end: int,
    viz_cfg,
) -> str:
    """Build the figure suptitle string from region coordinates and config."""

    def _fmt(pos: int) -> str:
        if pos >= 1_000_000:
            return f"{pos / 1_000_000:.2f}M".rstrip("0").rstrip(".")
        elif pos >= 1_000:
            return f"{pos / 1_000:.1f}k".rstrip("0").rstrip(".")
        return str(int(pos))

    if cell_type:
        return cell_type if cell_type.endswith("s") else f"{cell_type}s"

    plot_start_override = viz_cfg.get("plot_start", None)
    plot_end_override = viz_cfg.get("plot_end", None)
    if plot_start_override is not None or plot_end_override is not None:
        return f"Plot region: {chrom}:{_fmt(display_start)}-{_fmt(display_end)}"

    output_region_str = f"Output region: {chrom}:{_fmt(pred_start)}-{_fmt(pred_end)}"
    if viz_cfg.get("show_input_region", True):
        input_region_str = f"Input region: {chrom}:{_fmt(start)}-{_fmt(end)}"
        return f"{input_region_str}\n{output_region_str}"
    return output_region_str


def _add_boundary_lines(
    fig: plt.Figure,
    axes: list[plt.Axes],
    pred_start: int,
    pred_end: int,
    viz_cfg,
) -> None:
    """Draw vertical dashed lines spanning all panels to mark the prediction region boundaries."""
    if not viz_cfg.get("show_flanking_grey", True):
        return
    if viz_cfg.get("plot_start", None) is not None or viz_cfg.get("plot_end", None) is not None:
        return

    trans_x = axes[0].transData.transform
    trans_fig_inv = fig.transFigure.inverted().transform
    x_start_fig = trans_fig_inv(trans_x([[pred_start, 0]]))[0][0]
    x_end_fig = trans_fig_inv(trans_x([[pred_end, 0]]))[0][0]

    for x_fig in (x_start_fig, x_end_fig):
        fig.add_artist(
            Line2D(
                [x_fig, x_fig],
                [0.05, 0.92],
                transform=fig.transFigure,
                color="black",
                linestyle="--",
                linewidth=1.5,
                alpha=0.6,
                zorder=10,
            )
        )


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

    tracks_to_show = _determine_tracks(viz_cfg, attributions, ccre_tracks, genes, enhancers, phylop_scores)
    n_tracks = len(tracks_to_show)
    if n_tracks == 0:
        logger.warning("No tracks to display")
        return

    fig, axes = plt.subplots(
        n_tracks, 1, figsize=(viz_cfg.figsize_width, viz_cfg.figsize_per_track * n_tracks), sharex=True
    )
    if n_tracks == 1:
        axes = [axes]

    model_bin_size = cfg.model.get("bin_size", 128)
    coords = _compute_coordinates(start, end, model_bin_size, predictions, attributions)

    logger.info("Data shapes:")
    logger.info(f"  targets_full: {targets_full.shape}")
    logger.info(f"  predictions: {predictions.shape}")
    if attributions is not None:
        logger.info(f"  attributions: {attributions.shape}")
    if phylop_scores is not None:
        logger.info(f"  phylop_scores: {phylop_scores.shape}")

    display_start, display_end = _compute_display_range(start, end, coords["pred_start"], coords["pred_end"], viz_cfg)

    for track_name, ax in zip(tracks_to_show, axes, strict=True):
        if track_name == "target":
            _draw_target_track(
                ax,
                coords["input_bin_centers"],
                targets_full,
                coords["pred_start"],
                coords["pred_end"],
                start,
                end,
                display_start,
                display_end,
                viz_cfg,
            )
        elif track_name == "prediction":
            _draw_prediction_track(
                ax,
                coords["pred_bin_centers"],
                predictions,
                coords["pred_start"],
                coords["pred_end"],
                start,
                end,
                display_start,
                display_end,
                viz_cfg,
            )
        elif track_name == "attribution":
            _draw_attribution_track(ax, coords["attr_positions"], attributions, display_start, display_end, viz_cfg)
        elif track_name.startswith("ccres_"):
            i = int(track_name.split("_")[1])
            label, elements = ccre_tracks[i]
            ax.set_xlim(display_start, display_end)
            _draw_ccre_track(ax, elements, display_start, display_end, label)
            ax.yaxis.set_label_coords(-0.25, 0.5)
            style_track_axis(ax, show_grid=False)
        elif track_name == "genes":
            _draw_genomic_gene_track(ax, genes, display_start, display_end, viz_cfg)
        elif track_name == "enhancers":
            ax.set_xlim(display_start, display_end)
            _draw_enhancer_track(ax, enhancers, display_start, display_end)
            ax.yaxis.set_label_coords(-0.25, 0.5)
            style_track_axis(ax, show_grid=False)
        elif track_name == "phylop":
            _draw_phylop_track(ax, coords["input_bin_centers"], phylop_scores, display_start, display_end)

    axes[-1].set_xlim(display_start, display_end)
    _format_x_axis(axes, chrom)

    title = _format_genomic_title(
        chrom,
        start,
        end,
        coords["pred_start"],
        coords["pred_end"],
        cell_type,
        display_start,
        display_end,
        viz_cfg,
    )
    fig.suptitle(title, fontsize=28, y=0.995, weight="bold")

    plt.tight_layout()
    _add_boundary_lines(fig, axes, coords["pred_start"], coords["pred_end"], viz_cfg)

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
    dpi: int = 300,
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
# Companion utilities for plot_variant_effect
# ---------------------------------------------------------------------------


def rescale_variant_effect_axes(
    fig: plt.Figure,
    wt_bins: np.ndarray,
    alt_bins: np.ndarray,
    *,
    window_start: int,
    window_end: int,
    plot_start: int,
    plot_end: int,
    bin_size: int,
    signal_percentile: float = 99.5,
) -> None:
    """Rescale WT/ALT/delta axes of a :func:`plot_variant_effect` figure.

    Sets the y-limits of the first three axes (WT, ALT, delta) to values
    derived from the signal in the displayed genomic interval, rather than
    the global maximum.  This prevents a single distant peak from compressing
    the region of interest, in particular when zooming in on a small region
    of the sequence window.

    WT and ALT axes share a common upper limit at *signal_percentile* of
    combined |WT|/|ALT| in the displayed interval (use ``100.0`` for
    full-window views so no peaks are clipped).  The delta axis uses
    symmetric limits from |ALT − WT|.

    Parameters
    ----------
    fig
        Figure returned by :func:`plot_variant_effect`.
    wt_bins
        WT model output, shape ``(n_bins,)``.
    alt_bins
        ALT model output, same shape as *wt_bins*.
    window_start
        Genomic start of the prediction window (0-based).
    window_end
        Genomic end of the prediction window (0-based, exclusive).
    plot_start
        Start of the displayed region (genomic, 0-based).
    plot_end
        End of the displayed region (genomic, 0-based, exclusive).
    bin_size
        Genomic bp per output bin.
    signal_percentile
        Percentile used to cap the y-axis.  Default ``99.5`` clips extreme
        outliers; use ``100.0`` to show the true maximum.
    """
    axes = fig.axes
    if len(axes) < 3:
        return

    rel_start = (plot_start - window_start) / bin_size
    rel_end = (plot_end - window_start) / bin_size
    i0 = max(0, int(np.floor(rel_start)))
    i1 = min(len(wt_bins), int(np.ceil(rel_end)))
    if i1 <= i0:
        i0, i1 = 0, len(wt_bins)

    wt_view = wt_bins[i0:i1]
    alt_view = alt_bins[i0:i1]

    signal_cap = float(np.percentile(np.abs(np.concatenate([wt_view, alt_view])), signal_percentile))
    signal_ylim = max(signal_cap * 1.15, 1e-9)

    delta_cap = float(np.percentile(np.abs(alt_view - wt_view), signal_percentile))
    delta_ylim = max(delta_cap * 1.2, 1e-9)

    axes[0].set_ylim(0, signal_ylim)
    axes[1].set_ylim(0, signal_ylim)
    axes[2].set_ylim(-delta_ylim, delta_ylim)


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
