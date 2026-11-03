"""Render every shared plotting family on asymmetric synthetic data for visual review.

Usage::

    uv run python scripts/plotting_gallery.py --output-dir build/plotting-gallery [--formats png pdf]

Writes one file per family plus palette swatches with colour-vision-deficiency simulations, and
a two-panel manuscript-size export. Nothing here touches tutorials or repository assets.
"""

from __future__ import annotations

import argparse
import textwrap
from importlib.resources import as_file
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.image import imread

from regrex.plotting import (
    CATEGORY_COLORS,
    COLUMN_WIDTH,
    DOUBLE_COLUMN_WIDTH,
    NUCLEOTIDE_COLORS,
    PUBLICATION_RC,
    REGREX_COLORS,
    REX_POSES,
    SIGNAL_COLORS,
    add_rex,
    contrast_ratio,
    export_figure,
    illustrated_style,
    pixel_font,
    plot_contribution_scores,
    plot_contribution_tracks,
    plot_grouped_bars,
    plot_heatmap,
    plot_measured_predicted,
    plot_roc,
    plot_signed_bars,
    plot_tracks,
    publication_style,
    relative_ticks,
    rex_image,
    simulate_color_vision_deficiency,
)
from regrex.plotting.palettes import ColorVisionDeficiency
from regrex.utils.logger import setup_logger

logger = setup_logger("plotting_gallery")
DPI = 300  # overridden by --dpi


def _synthetic_scores(rng: np.random.Generator, length: int) -> tuple[np.ndarray, np.ndarray]:
    sequence = rng.integers(0, 4, size=length)
    scores = rng.normal(0, 0.1, size=(length, 4))
    motif = slice(length // 3, length // 3 + 8)
    scores[motif] += 0.9 * np.eye(4)[sequence[motif]]  # strong positive observed-base scores
    scores[length // 2 : length // 2 + 5] -= 0.5 * np.eye(4)[sequence[length // 2 : length // 2 + 5]]
    return scores, sequence


def swatches(out: Path, formats: list[str]) -> None:
    rows = [
        ("nucleotide", list(NUCLEOTIDE_COLORS.values()), list(NUCLEOTIDE_COLORS)),
        ("category", list(CATEGORY_COLORS), [str(i) for i in range(len(CATEGORY_COLORS))]),
    ]
    rows.append(("signal", list(SIGNAL_COLORS.values()), list(SIGNAL_COLORS)))
    kinds: list[ColorVisionDeficiency | Literal["normal"]] = ["normal", "protan", "deutan", "tritan"]
    fig, axes = plt.subplots(len(rows), len(kinds), figsize=(DOUBLE_COLUMN_WIDTH, 0.9 * len(rows) + 0.5))
    for row_axes, (name, colors, labels) in zip(axes, rows, strict=True):
        for ax, kind in zip(row_axes, kinds, strict=True):
            shown = colors if kind == "normal" else simulate_color_vision_deficiency(colors, kind)
            ax.bar(range(len(shown)), 1, color=shown, width=1)
            ax.set_xticks(range(len(shown)), labels, fontsize=5, rotation=90 if len(labels) > 5 else 0)
            ax.set_yticks([])
            ax.set_xlim(-0.5, len(shown) - 0.5)
            ax.spines[:].set_visible(False)
            if kind == "normal":
                ax.set_ylabel(name, rotation=0, ha="right", va="center")
            if name == "nucleotide":
                ax.set_title(kind)
    fig.tight_layout()
    export_figure(fig, out / "palette_swatches", formats=formats, dpi=DPI)
    plt.close(fig)
    for base, color in NUCLEOTIDE_COLORS.items():
        logger.info("%s %s contrast on white %.2f", base, color, contrast_ratio(color))


def logos(out: Path, formats: list[str], rng: np.random.Generator) -> None:
    scores, sequence = _synthetic_scores(rng, 61)
    tss, start = 1_000_030, 1_000_000  # nonzero origin, TSS inside the window
    regions = [(1_000_010, 1_000_018), (1_000_014, 1_000_020), (1_000_040, 1_000_048)]
    labels = ["SP1", "NRF1", "YY1"]
    fig, axes = plt.subplots(3, 1, figsize=(DOUBLE_COLUMN_WIDTH, 5.4), sharex=False)
    plot_contribution_scores(
        scores,
        sequence,
        ax=axes[0],
        start=start,
        origin=tss,
        regions=regions,
        region_labels=labels,
        mark=tss,
        mark_label="TSS",
        tick_step=10,
        title="forward strand, observed base",
    )
    plot_contribution_scores(
        scores,
        sequence,
        ax=axes[1],
        start=start,
        origin=tss,
        strand="-",
        regions=regions,
        region_labels=labels,
        mark=tss,
        tick_step=10,
        title="reverse strand: complemented letters keep their own colours",
    )
    plot_contribution_scores(
        scores,
        sequence,
        ax=axes[2],
        style="bar",
        start=start,
        origin=tss,
        regions=regions,
        region_labels=labels,
        mark=tss,
        tick_step=10,
        title="per-base bars",
    )
    fig.tight_layout()
    export_figure(fig, out / "contribution_logos", formats=formats, dpi=DPI)
    plt.close(fig)
    fig = plot_contribution_scores(scores, ax=None, start=start, title="full logo, input positions, no sequence")
    export_figure(fig, out / "contribution_logo_full", formats=formats, dpi=DPI)
    plt.close(fig)


def contribution_tracks(out: Path, formats: list[str], rng: np.random.Generator) -> None:
    """One logo row per cell type on a shared scale: the contrast row is flat because it contributes little."""
    scores, sequence = _synthetic_scores(rng, 61)
    tss, start = 1_000_030, 1_000_000
    stacked = np.stack([scores, 0.3 * scores + rng.normal(0, 0.03, scores.shape)])
    fig, _ = plot_contribution_tracks(
        stacked,
        sequence,
        ["K562 CAGE, active", "HepG2 CAGE, contrast"],
        start=start,
        origin=tss,
        regions=[(1_000_010, 1_000_018), (1_000_040, 1_000_048)],
        region_labels=["SP1", "YY1"],
        mark=tss,
        mark_label="TSS",
        tick_step=10,
        title="IG per cell type (synthetic demonstration)",
        figsize=(DOUBLE_COLUMN_WIDTH, 3.6),
    )
    export_figure(fig, out / "contribution_tracks", formats=formats, dpi=DPI)
    plt.close(fig)


def tracks(out: Path, formats: list[str], rng: np.random.Generator) -> None:
    bins, n_tracks, bin_size, start = 96, 4, 128, 5_000_000
    x = start + (np.arange(bins) + 0.5) * bin_size
    truth = np.stack([np.exp(-((np.arange(bins) - 30 - 12 * i) ** 2) / 40) * (1 + i) for i in range(n_tracks)], axis=1)
    pred = truth * rng.uniform(0.7, 1.2, size=truth.shape) + rng.normal(0, 0.05, size=truth.shape).clip(0)
    fig, _ = plot_tracks(
        pred,
        ["Microglia", "Astrocytes", "D1 MSN", "D2 MSN"],
        x=x,
        reference=truth,
        highlight=[(x[28], x[36])],
        highlight_labels=["enhancer"],
        reference_label="target",
        title="prediction over target underlay",
        xlabel="chr1 position (bp)",
    )
    export_figure(fig, out / "tracks", formats=formats, dpi=DPI)
    plt.close(fig)
    fig, _ = plot_tracks(
        pred[:, :1],
        ["HepG2 CAGE"],
        x=(x - x[40]) / 1e3,
        highlight=[(-0.3, 0.3)],
        highlight_labels=["explained window"],
        xlabel="Distance from TSS (kb)",
        figsize=(COLUMN_WIDTH, 1.6),
    )
    export_figure(fig, out / "track_single", formats=formats, dpi=DPI)
    plt.close(fig)


def scatter(out: Path, formats: list[str], rng: np.random.Generator) -> None:
    measured = rng.normal(0, 1, 600)
    predicted = 0.6 * measured + rng.normal(0, 0.6, 600)
    predicted[:5] = np.nan  # dropped pairs must not enter the metrics
    significant = np.abs(measured) > 1.5
    fig = plot_measured_predicted(
        measured,
        predicted,
        zero_lines=True,
        highlight=significant,
        highlight_label="P < 1e-5",
        base_label="P ≥ 1e-5",
        metrics=("pearson", "spearman"),
        xlabel="Measured log2(alt / ref)",
        ylabel="Predicted log2(alt / ref)",
        title="LDLR-style variant effects",
    )
    export_figure(fig, out / "scatter", formats=formats, dpi=DPI)
    plt.close(fig)


def bars(out: Path, formats: list[str], rng: np.random.Generator) -> None:
    frame = pd.DataFrame(
        rng.uniform(0.2, 1.0, size=(3, 3)),
        index=["track 0", "track 4", "track 9"],
        columns=["random", "padding", "shuffle"],
    )
    fig = plot_grouped_bars(frame, ylabel="predicted signal", legend_title="fill", title="grouped bars")
    export_figure(fig, out / "grouped_bars", formats=formats, dpi=DPI)
    plt.close(fig)
    effects = rng.normal(0, 1, 12)
    fig = plot_signed_bars(
        effects,
        [f"motif {i}" for i in range(12)],
        horizontal=True,
        value_label="mean prediction change",
        title="signed category bars",
    )
    export_figure(fig, out / "signed_bars_categories", formats=formats, dpi=DPI)
    plt.close(fig)
    positions = np.arange(-40, 41)
    fig = plot_signed_bars(
        rng.normal(0, 0.3, len(positions)),
        x=positions,
        color=SIGNAL_COLORS["predicted"],
        value_label="log2 effect",
        axis_label="Position relative to TSS (bp)",
    )
    relative_ticks(fig.axes[0], 0, 10)
    export_figure(fig, out / "signed_bars_positions", formats=formats, dpi=DPI)
    plt.close(fig)


def heatmaps(out: Path, formats: list[str], rng: np.random.Generator) -> None:
    corr = rng.uniform(-0.4, 0.95, size=(9, 1))
    corr[3, 0] = np.nan
    fig = plot_heatmap(
        corr,
        row_labels=[f"cell type {i}" for i in range(9)],
        col_labels=["r"],
        kind="diverging",
        vmin=-1,
        vmax=1,
        annotate=True,
        colorbar_label="Pearson r",
        title="validation correlation",
    )
    export_figure(fig, out / "heatmap_diverging", formats=formats, dpi=DPI)
    plt.close(fig)
    fig = plot_heatmap(
        rng.gamma(2, 1, size=(12, 50)),
        row_labels=[f"ct {i}" for i in range(12)],
        colorbar_label="predicted accessibility",
        xlabel="region",
        title="sequential magnitudes",
    )
    export_figure(fig, out / "heatmap_sequential", formats=formats, dpi=DPI)
    plt.close(fig)


def roc(out: Path, formats: list[str], rng: np.random.Generator) -> None:
    curves = {}
    for name, strength in (("neuron", 2.0), ("glia", 1.0), ("other", 0.3)):
        y = rng.integers(0, 2, 300)
        curves[name] = (y, y * strength + rng.normal(0, 1, 300))
    fig = plot_roc(curves, title="held-out fold ROC")
    export_figure(fig, out / "roc", formats=formats, dpi=DPI)
    plt.close(fig)


def manuscript_panel(out: Path, formats: list[str], rng: np.random.Generator) -> None:
    scores, sequence = _synthetic_scores(rng, 41)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH, 2.4), gridspec_kw={"width_ratios": [2, 1]})
    plot_contribution_scores(
        scores, sequence, ax=axes[0], origin=20, mark=20, mark_label="TSS", tick_step=10, title="a"
    )
    measured = rng.normal(0, 1, 200)
    plot_measured_predicted(measured, 0.7 * measured + rng.normal(0, 0.5, 200), ax=axes[1], title="b")
    fig.tight_layout()
    export_figure(fig, out / "manuscript_two_panel", formats=formats, dpi=max(DPI, 600))
    plt.close(fig)


def _explainer_data(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bins = 60
    x = np.arange(bins)
    truth = np.exp(-((x - 25) ** 2) / 30) * 3 + np.exp(-((x - 45) ** 2) / 12)
    pred = truth * rng.uniform(0.8, 1.1, size=bins)
    measured = rng.normal(0, 1, 80)
    return truth, pred, measured, 0.8 * measured + rng.normal(0, 0.4, 80)


def _draw_explainer(fig: plt.Figure, data: tuple[np.ndarray, ...], colors: list[str], *, stacked: bool = False) -> None:
    """Tracks beside (or above, when *stacked*) a measured-versus-predicted panel, from the same demo data."""
    truth, pred, measured, predicted = data
    if stacked:
        grid = fig.add_gridspec(3, 1, height_ratios=[1, 1, 2])
        track_axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]
        scatter_ax = fig.add_subplot(grid[2, 0])
    else:
        grid = fig.add_gridspec(2, 2, width_ratios=[2, 1])
        track_axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]
        scatter_ax = fig.add_subplot(grid[:, 1])
    plot_tracks(
        np.stack([truth, pred], axis=1),
        ["measured", "predicted"],
        colors=colors,
        axes=track_axes,
        xlabel="position (bins)",
    )
    if stacked:  # the narrow canvas fits the titles only over two lines
        track_title, scatter_title = "a model reads\nthe sequence…", "…and we check it\nagainst data"
    else:
        track_title, scatter_title = "a model reads the sequence…", "…and we check it against data"
    track_axes[0].set_title(track_title)
    plot_measured_predicted(measured, predicted, ax=scatter_ax, color=colors[0], size=18, title=scatter_title)


def illustrated(out: Path, formats: list[str], rng: np.random.Generator) -> None:
    """The comic RegRex look: Rex presents a demo result; also a narrow rendering and the undecorated export."""
    data = _explainer_data(rng)
    note = "Synthetic demo data. Dots: one prediction per measurement; the dashed line is agreement."
    brand = [REGREX_COLORS["dark_green"], REGREX_COLORS["guitar_blue"]]
    with illustrated_style():
        fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, 3.4))
        _draw_explainer(fig, data, brand)
        add_rex(fig, note=note, width=0.2)
        export_figure(fig, out / "illustrated_explainer", formats=formats, dpi=DPI)
        plt.close(fig)
        fig = plt.figure(figsize=(COLUMN_WIDTH, 5.6))
        _draw_explainer(fig, data, brand, stacked=True)
        add_rex(fig, pose="guitar", note="Synthetic demo data", width=0.28)
        export_figure(fig, out / "illustrated_explainer_narrow", formats=formats, dpi=DPI)
        plt.close(fig)
    with publication_style():
        fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, 3.2))
        _draw_explainer(fig, data, [SIGNAL_COLORS["observed"], SIGNAL_COLORS["predicted"]])
        fig.tight_layout()
        export_figure(fig, out / "illustrated_explainer_plain", formats=formats, dpi=DPI)
        plt.close(fig)
    with illustrated_style():
        _draw_pose_sheet(out, formats)


def _draw_pose_sheet(out: Path, formats: list[str]) -> None:
    """Every packaged Rex pose with its name in the pixel face and what it introduces."""
    poses = list(REX_POSES)
    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE_COLUMN_WIDTH, 6.6))
    for ax, pose in zip(axes.ravel(), poses, strict=True):
        with as_file(rex_image(pose)) as path:
            ax.imshow(imread(path))
        ax.set_axis_off()
        ax.set_title(pose, fontproperties=pixel_font(8), pad=8)
        ax.text(
            0.5, -0.03, textwrap.fill(REX_POSES[pose], 26), transform=ax.transAxes, ha="center", va="top", fontsize=8
        )
    fig.suptitle("RegRex", fontproperties=pixel_font(14), y=0.99)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.12, hspace=0.75, wspace=0.1)
    export_figure(fig, out / "illustrated_poses", formats=formats, dpi=DPI)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--formats", nargs="+", default=["png"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dpi", type=int, default=300, help="raster resolution for PNG output")
    args = parser.parse_args()
    global DPI
    DPI = args.dpi
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    with plt.style.context(PUBLICATION_RC):
        swatches(args.output_dir, args.formats)
        logos(args.output_dir, args.formats, rng)
        contribution_tracks(args.output_dir, args.formats, rng)
        tracks(args.output_dir, args.formats, rng)
        scatter(args.output_dir, args.formats, rng)
        bars(args.output_dir, args.formats, rng)
        heatmaps(args.output_dir, args.formats, rng)
        roc(args.output_dir, args.formats, rng)
        manuscript_panel(args.output_dir, args.formats, rng)
    illustrated(args.output_dir, args.formats, rng)
    logger.info("Gallery written to %s", args.output_dir)


if __name__ == "__main__":
    main()
