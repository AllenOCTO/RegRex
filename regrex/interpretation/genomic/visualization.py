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
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
from omegaconf import DictConfig

from regrex.plotting import SIGNAL_COLORS, font_scale_rc, legend_below, publication_style, style_axis
from regrex.utils.crop_geometry import center_crop_bins_to_bp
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
    # The model crops its binned output on the bin grid, so locate the predicted span
    # from the bin-grid crop rather than halving the bp difference.
    crop_bp_start, crop_bp_end = center_crop_bins_to_bp(input_length, model_bin_size, n_pred_bins)
    pred_start = start + crop_bp_start
    pred_end = start + crop_bp_end
    n_input_bins = input_length // model_bin_size

    logger.info("Coordinate system:")
    logger.info(f"  Full region: {start:,} - {end:,} ({input_length:,} bp)")
    logger.info(f"  Central region: {pred_start:,} - {pred_end:,} ({output_length:,} bp)")
    logger.info(f"  Edge crop: {crop_bp_start:,} bp before, {input_length - crop_bp_end:,} bp after")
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
    ax.fill_between(input_bin_centers, 0, targets_full, color=SIGNAL_COLORS["observed"], alpha=0.7, linewidth=0)
    ax.set_ylabel("Target", rotation=0, ha="right", va="center")
    ax.set_ylim(0, np.max(targets_full) * 1.1 if np.max(targets_full) > 0 else 1)
    ax.set_xlim(display_start, display_end)
    style_axis(ax)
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
    ax.fill_between(pred_bin_centers, 0, predictions, color=SIGNAL_COLORS["predicted"], alpha=0.7, linewidth=0)
    ax.set_ylabel("Prediction", rotation=0, ha="right", va="center")
    ax.set_ylim(0, np.max(predictions) * 1.1 if np.max(predictions) > 0 else 1)
    ax.set_xlim(display_start, display_end)
    style_axis(ax)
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
        ax.set_ylabel("Contribution\nScore", rotation=0, ha="right", va="center")
        ax.set_xlim(display_start, display_end)
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
        style_axis(ax)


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
    ax.set_ylabel("Genes", rotation=0, ha="right", va="center")
    ax.set_yticks([])
    style_axis(ax, grid=False)


def _draw_phylop_track(
    ax: plt.Axes,
    bin_centers: np.ndarray,
    phylop_scores: np.ndarray,
    display_start: int,
    display_end: int,
) -> None:
    """Draw the PhyloP conservation score track."""
    ax.fill_between(bin_centers, 0, phylop_scores, color=SIGNAL_COLORS["conservation"], alpha=0.5, linewidth=0)
    ax.plot(bin_centers, phylop_scores, color=SIGNAL_COLORS["conservation"], linewidth=0.5, alpha=0.8)
    ax.set_ylabel("PhyloP\nConservation", rotation=0, ha="right", va="center")
    ax.set_xlim(display_start, display_end)
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
    style_axis(ax)


def _format_x_axis(axes: list[plt.Axes], chrom: str) -> None:
    """Apply the genomic-coordinate x-axis label and tick formatting to the bottom axis."""
    from matplotlib.ticker import FuncFormatter

    def _fmt_tick(x, pos):
        return f"{x:,.0f}"  # full genomic coordinates with thousands separators, as in regrex.plotting.plot_tracks

    axes[-1].set_xlabel(f"{chrom} Position (bp)")
    axes[-1].tick_params(axis="x")
    axes[-1].xaxis.set_major_formatter(FuncFormatter(_fmt_tick))


def _legend_for_rows(ax: plt.Axes, entries: list[Artist]) -> None:
    """One legend under the bottom row for the labelled artists of every stacked row (first label wins)."""
    unique: dict[str, Artist] = {}
    for handle in entries:
        unique.setdefault(str(handle.get_label()), handle)
    if unique:
        legend_below(ax, list(unique.values()), list(unique), max_columns=5)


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
            return f"{pos / 1_000_000:.2f}".rstrip("0").rstrip(".") + "M"
        elif pos >= 1_000:
            return f"{pos / 1_000:.1f}".rstrip("0").rstrip(".") + "k"
        return str(int(pos))

    if cell_type:
        return f"{cell_type}: {chrom}:{_fmt(pred_start)}-{_fmt(pred_end)}"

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
    viz_cfg: DictConfig,
    output_dir: Path,
    cell_type: str = None,
    enhancers: list = None,
    ccre_tracks: list = None,
    *,
    bin_size: int = 128,
) -> None:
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
        viz_cfg: Visualization settings, such as output_file, dpi and track visibility.
        output_dir: Output directory for saving plots
        cell_type: Cell type name to display (optional)
        enhancers: List of enhancer dictionaries with keys: start, end, gene, celltypes (optional)
        ccre_tracks: List of (label, elements) tuples where elements is a list of cCRE dicts.
            Each entry renders as a separate track row. Example:
            [("All cCREs", all_ccres), ("Immune B/T", immune_ccres)]
        bin_size: Base pairs per prediction/target bin (default: 128).

    Examples:
        >>> plot_genomic_region(
        ...     "chr1", 1000000, 1196608, predictions, targets, attributions,
        ...     genes, phylop, viz_cfg, output_dir, bin_size=128
        ... )
    """
    tracks_to_show = _determine_tracks(viz_cfg, attributions, ccre_tracks, genes, enhancers, phylop_scores)
    n_tracks = len(tracks_to_show)
    if n_tracks == 0:
        logger.warning("No tracks to display")
        return

    with publication_style(**font_scale_rc(viz_cfg.figsize_width)):
        fig, axes = plt.subplots(
            n_tracks, 1, figsize=(viz_cfg.figsize_width, viz_cfg.figsize_per_track * n_tracks), sharex=True
        )
    if n_tracks == 1:
        axes = [axes]

    coords = _compute_coordinates(start, end, bin_size, predictions, attributions)

    logger.info("Data shapes:")
    logger.info(f"  targets_full: {targets_full.shape}")
    logger.info(f"  predictions: {predictions.shape}")
    if attributions is not None:
        logger.info(f"  attributions: {attributions.shape}")
    if phylop_scores is not None:
        logger.info(f"  phylop_scores: {phylop_scores.shape}")

    display_start, display_end = _compute_display_range(start, end, coords["pred_start"], coords["pred_end"], viz_cfg)

    legend_entries: list[Artist] = []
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
            legend_entries.extend(_draw_ccre_track(ax, elements, display_start, display_end, label))
            style_axis(ax, grid=False)
        elif track_name == "genes":
            _draw_genomic_gene_track(ax, genes, display_start, display_end, viz_cfg)
        elif track_name == "enhancers":
            ax.set_xlim(display_start, display_end)
            _draw_enhancer_track(ax, enhancers, display_start, display_end)
            style_axis(ax, grid=False)
        elif track_name == "phylop":
            _draw_phylop_track(ax, coords["input_bin_centers"], phylop_scores, display_start, display_end)

    axes[-1].set_xlim(display_start, display_end)
    _format_x_axis(axes, chrom)
    _legend_for_rows(axes[-1], legend_entries)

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
    fig.suptitle(title, y=0.995, weight="bold")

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
    *,
    input_length: int | None = None,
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
        Genomic coordinates of the biological sequence (0-based, half-open).
    input_length
        Model input length, including right padding on short contigs. Defaults to the genomic span.
        Output bins are located on this grid and clipped to their overlap with the contig.
    var_pos
        Variant position (0-based, within the window).
    ref_base
        Reference base character.
    alt_allele
        Alternate (risk) allele character.
    wt_bins
        WT model output, shape `(output_bins,)`. The bins are drawn centred in the window, as for a
        model that crops its output equally from both ends of the input.
    alt_bins
        ALT model output, same shape as *wt_bins*.
    bin_size
        Genomic bp per output bin, the model's `bin_size` (used for WT/ALT/delta track x-axis).
    model_bin_size
        Genomic bp per input bin used for annotation tracks (PhyloP).  When
        `None`, falls back to *bin_size*.
    title
        Figure title.
    genes, phylop_scores, ccre_tracks, enhancers
        Optional annotation data — same format as `plot_genomic_region()`.
    figsize_width
        Figure width in inches.
    figsize_per_track
        Height in inches per track row.
    dpi
        Figure DPI.
    plot_start, plot_end
        Optional custom plot region (genomic coordinates). If specified, zooms
        the x-axis to this subset of the sequence window. When `None`, shows
        the full window.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n_bins = len(wt_bins)
    # The output bins cover the centre of the input window, cropped on the bin grid as models such
    # as Enformer crop their binned output.
    content_length = window_end - window_start
    if input_length is None:
        input_length = content_length
    if not 0 < content_length <= input_length:
        msg = f"Expected a genomic span in [1, {input_length}] bp, got {content_length} bp."
        logger.error(msg)
        raise ValueError(msg)
    if n_bins * bin_size > input_length:
        msg = (
            f"{n_bins} output bins of {bin_size} bp do not fit in the {input_length:,} bp model input "
            f"{chrom}:{window_start}-{window_end}; pass the model's output bin size and the input window it predicted from."
        )
        logger.error(msg)
        raise ValueError(msg)
    crop_start, _ = center_crop_bins_to_bp(input_length, bin_size, n_bins)
    bin_starts = window_start + crop_start + np.arange(n_bins) * bin_size
    if content_length < input_length:
        # Draw the genomic part of each bin at its actual extent. The centre of a partial
        # bin can lie in padding, and fully padded bins have no genomic coordinates.
        visible = bin_starts < window_end
        left = bin_starts[visible]
        prediction_x = np.column_stack((left, np.minimum(left + bin_size, window_end))).ravel()
        wt_bins = np.repeat(wt_bins[visible], 2)
        alt_bins = np.repeat(alt_bins[visible], 2)
    else:
        prediction_x = bin_starts + bin_size / 2
    delta_bins = alt_bins - wt_bins
    var_genomic = window_start + var_pos  # genomic coordinate of variant
    _model_bin_size = model_bin_size if model_bin_size is not None else bin_size

    # Determine x-axis display range: custom region or full window
    display_start = max(window_start, plot_start) if plot_start is not None else window_start
    display_end = min(window_end, plot_end) if plot_end is not None else window_end
    if display_end <= display_start:
        msg = f"Plot range must overlap the genomic window {chrom}:{window_start}-{window_end}."
        logger.error(msg)
        raise ValueError(msg)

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
    with publication_style(**font_scale_rc(figsize_width)):
        fig, axes = plt.subplots(
            n_tracks,
            1,
            figsize=(figsize_width, figsize_per_track * n_tracks),
            sharex=True,
        )
    if n_tracks == 1:
        axes = [axes]

    y_max = max(np.max(np.abs(wt_bins), initial=0), np.max(np.abs(alt_bins), initial=0), 1e-9) * 1.15

    legend_entries: list[Artist] = []
    for ax_i, track_name in enumerate(tracks):
        ax = axes[ax_i]

        if track_name == "wt":
            if not len(wt_bins):
                ax.text(0.5, 0.5, "Output bins fall outside the contig", ha="center", transform=ax.transAxes)
            ax.fill_between(prediction_x, 0, wt_bins, color=SIGNAL_COLORS["reference"], alpha=0.75, linewidth=0)
            ax.plot(prediction_x, wt_bins, color=SIGNAL_COLORS["reference"], linewidth=0.6)
            ax.set_ylabel(f"WT (ref {ref_base})", rotation=0, ha="right", va="center")
            ax.set_ylim(0, y_max)

        elif track_name == "alt":
            ax.fill_between(prediction_x, 0, alt_bins, color=SIGNAL_COLORS["alternative"], alpha=0.75, linewidth=0)
            ax.plot(prediction_x, alt_bins, color=SIGNAL_COLORS["alternative"], linewidth=0.6)
            ax.set_ylabel(f"ALT ({alt_allele})", rotation=0, ha="right", va="center")
            ax.set_ylim(0, y_max)

        elif track_name == "delta":
            ax.fill_between(
                prediction_x,
                delta_bins,
                0,
                where=delta_bins >= 0,
                color=SIGNAL_COLORS["alternative"],
                alpha=0.65,
                linewidth=0,
                label="ALT > WT",
            )
            ax.fill_between(
                prediction_x,
                delta_bins,
                0,
                where=delta_bins < 0,
                color=SIGNAL_COLORS["reference"],
                alpha=0.65,
                linewidth=0,
                label="ALT < WT",
            )
            ax.axhline(0, color="black", linewidth=0.5)
            ax.set_ylabel("Δ (ALT−WT)", rotation=0, ha="right", va="center")
            legend_entries.extend(ax.get_legend_handles_labels()[0])

        elif track_name == "genes":
            _draw_gene_track(ax, genes, display_start, display_end)

        elif track_name == "phylop":
            input_bin_centers = window_start + (np.arange(len(phylop_scores)) + 0.5) * _model_bin_size
            ax.fill_between(
                input_bin_centers, 0, phylop_scores, color=SIGNAL_COLORS["conservation"], alpha=0.5, linewidth=0
            )
            ax.plot(input_bin_centers, phylop_scores, color=SIGNAL_COLORS["conservation"], linewidth=0.4, alpha=0.8)
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
            ax.set_ylabel("PhyloP", rotation=0, ha="right", va="center")

        elif track_name.startswith("ccres_"):
            idx = int(track_name.split("_")[1])
            label, elems = ccre_tracks[idx]
            legend_entries.extend(_draw_ccre_track(ax, elems, display_start, display_end, label))

        elif track_name == "enhancers":
            _draw_enhancer_track(ax, enhancers, display_start, display_end)

        # Draw a bold red tick mark on the three signal tracks only
        if track_name in ("wt", "alt", "delta"):
            trans = blended_transform_factory(ax.transData, ax.transAxes)
            ax.plot(
                [var_genomic, var_genomic],
                [0, -0.045],
                color=SIGNAL_COLORS["alternative"],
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
                    color=SIGNAL_COLORS["alternative"],
                    fontweight="bold",
                    ha="center",
                    va="top",
                    clip_on=False,
                )

        ax.set_xlim(display_start, display_end)
        style_axis(ax, grid=(track_name not in ("genes", "enhancers") and not track_name.startswith("ccres_")))

    axes[-1].set_xlabel(f"{chrom} position (bp)")
    axes[-1].tick_params(axis="x")

    # Reduce tick density for cleaner appearance
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))

    # Format x-axis tick labels with M/k suffixes and 3 significant figures
    def format_coord(x, pos):
        return f"{x:,.0f}"  # full genomic coordinates with thousands separators, as in regrex.plotting.plot_tracks

    axes[-1].xaxis.set_major_formatter(FuncFormatter(format_coord))
    _legend_for_rows(axes[-1], legend_entries)

    # Use manual layout instead of tight_layout for better control
    # Left margin accommodates horizontal y-axis labels
    fig.subplots_adjust(left=0.18, right=0.95, top=0.9, bottom=0.08, hspace=0.3)

    if title:
        fig.suptitle(title, weight="bold", linespacing=1.3)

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
    ax.set_ylabel("Genes", rotation=0, ha="right", va="center")
    ax.set_yticks([])


def _draw_ccre_track(ax: plt.Axes, elements: list, start: int, end: int, label: str) -> list[mpatches.Patch]:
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
    ax.set_ylim(0, 1.5)
    ax.set_ylabel(label, rotation=0, ha="right", va="center")
    ax.set_yticks([])
    return handles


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
                facecolor=SIGNAL_COLORS["highlight"],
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
    ax.set_ylabel("Enhancers", rotation=0, ha="right", va="center")
    ax.set_yticks([])
