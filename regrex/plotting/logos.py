"""Contribution-score logos and per-base bars with genomic origin, strand and annotations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

from regrex.plotting.annotations import Interval, mark_position, shade_regions
from regrex.plotting.palettes import NUCLEOTIDE_COLORS, nucleotide_color_scheme
from regrex.plotting.style import COLUMN_WIDTH, MAX_LOGO_POSITIONS, check_point_budget, resolve_axes
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import IDX_TO_NUC, NUM_BASES

logger = setup_logger(__name__)

Strand = Literal["+", "-"]
BASES = "ACGT"


def plot_contribution_scores(
    scores: np.ndarray,
    seq_indices: np.ndarray | None = None,
    *,
    style: Literal["logo", "bar"] = "logo",
    title: str = "",
    colors: dict[str, str] | None = None,
    figsize: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
    start: int = 0,
    origin: int | None = None,
    strand: Strand = "+",
    regions: Sequence[Interval] | None = None,
    region_labels: Sequence[str] | None = None,
    region_colors: Sequence[str] | str | None = None,
    mark: int | None = None,
    mark_label: str | None = None,
    tick_step: int | None = None,
    xlabel: str | None = None,
    ylabel: str = "Contribution score",
    max_positions: int = MAX_LOGO_POSITIONS,
) -> plt.Figure:
    """Draw contribution scores as a sequence logo or as per-base bars.

    Args:
        scores: ``(L, 4)`` scores in genome orientation; columns are A, C, G, T.
        seq_indices: ``(L,)`` integer-encoded sequence (A=0 … T=3, N=4, padding=-1). With
            ``style="logo"`` it restricts the logo to the observed base; ``style="bar"`` requires it.
        style: ``"logo"`` (letters via logomaker) or ``"bar"`` (one nucleotide-coloured bar per base).
        title: Axes title.
        colors: Overrides for :data:`~regrex.plotting.palettes.NUCLEOTIDE_COLORS`.
        figsize: Figure size in inches when no *ax* is given.
        ax: Existing axes to draw on; a styled figure is created when ``None``.
        start: Input position of ``scores[0]``.
        origin: Input position shown at x = 0 (for example a TSS). ``None`` labels the x axis with
            input positions.
        strand: ``"-"`` shows the reverse complement: letters are complemented, colours follow
            the displayed letter, and the axis reads in the gene's direction (x increases away
            from *origin* along the gene; without *origin* the axis is inverted so input positions
            stay genomic).
        regions: Half-open ``[a, b)`` input-position intervals to shade, such as motif hits.
        region_labels: One label per region; overlapping labels stack on separate rows.
        region_colors: One colour per region or a single colour.
        mark: Input position to mark with a dotted vertical line, such as a TSS.
        mark_label: Legend label for *mark*.
        tick_step: Spacing of x ticks in bp.
        xlabel: X label; defaults to a description of the coordinate system.
        ylabel: Y label.
        max_positions: Readability and speed budget; longer inputs raise a
            :class:`~regrex.plotting.style.PlotBudgetWarning`.

    Returns:
        The figure holding the axes. Scores, signs and sequence identity are drawn as given.
    """
    if style not in ("logo", "bar"):
        msg = f"style must be 'logo' or 'bar', got {style!r}"
        logger.error(msg)
        raise ValueError(msg)
    if scores.ndim != 2 or scores.shape[1] != NUM_BASES:
        msg = f"scores must have shape (L, {NUM_BASES}), got {scores.shape}"
        logger.error(msg)
        raise ValueError(msg)
    if seq_indices is not None and seq_indices.shape != (scores.shape[0],):
        msg = f"seq_indices must have shape ({scores.shape[0]},), got {seq_indices.shape}"
        logger.error(msg)
        raise ValueError(msg)
    if style == "bar" and seq_indices is None:
        msg = "seq_indices is required for style='bar'"
        logger.error(msg)
        raise ValueError(msg)
    if strand not in ("+", "-"):
        msg = f"strand must be '+' or '-', got {strand!r}"
        logger.error(msg)
        raise ValueError(msg)

    length = scores.shape[0]
    check_point_budget(length, max_positions, "contribution plot")
    x, display_scores, display_indices = _display_frame(scores, seq_indices, start, origin, strand)
    to_x = _position_mapper(origin, strand)

    fig, ax, owns_figure = resolve_axes(ax, figsize or (min(max(length * 0.05, COLUMN_WIDTH), 16.0), 2.2))
    scheme = nucleotide_color_scheme(colors)
    if style == "logo":
        _draw_logo(ax, x, display_scores, display_indices, scheme)
    else:
        _draw_bars(ax, x, display_scores, display_indices, scheme)

    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
    if strand == "-" and origin is None:
        ax.invert_xaxis()
    label_rows = 0
    if regions:
        extents = [_region_extent(a, b, to_x) for a, b in regions]
        texts = shade_regions(ax, extents, labels=region_labels, colors=region_colors)
        label_rows = len({round(text.get_position()[1], 3) for text in texts})
    if mark is not None:
        mark_position(ax, to_x(np.asarray([mark]))[0], label=mark_label)
        if mark_label:
            ax.legend(loc="upper right")
    if tick_step is not None:
        ax.xaxis.set_major_locator(MultipleLocator(tick_step))
    ax.set_xlabel(xlabel if xlabel is not None else _default_xlabel(origin, strand))
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=4 + 12 * label_rows)  # keep the title above stacked region labels
    if owns_figure:
        fig.tight_layout()
    return fig


def _position_mapper(origin: int | None, strand: Strand):
    """Return the function mapping input positions to x coordinates."""
    if origin is None:
        return lambda positions: np.asarray(positions, dtype=float)
    if strand == "+":
        return lambda positions: np.asarray(positions, dtype=float) - origin
    return lambda positions: origin - np.asarray(positions, dtype=float)


def _display_frame(
    scores: np.ndarray,
    seq_indices: np.ndarray | None,
    start: int,
    origin: int | None,
    strand: Strand,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return ascending x coordinates with the scores and indices of the letters displayed there."""
    positions = start + np.arange(scores.shape[0])
    x = _position_mapper(origin, strand)(positions)
    display_scores = np.asarray(scores, dtype=float)
    display_indices = None if seq_indices is None else np.asarray(seq_indices).astype(int)
    if strand == "-":
        display_scores = display_scores[:, ::-1]  # column b becomes its complement 3 - b
        if display_indices is not None:
            is_base = (display_indices >= 0) & (display_indices < NUM_BASES)
            display_indices = np.where(is_base, NUM_BASES - 1 - display_indices, display_indices)
    if x[0] > x[-1]:
        x, display_scores = x[::-1], display_scores[::-1]
        display_indices = None if display_indices is None else display_indices[::-1]
    return x, display_scores, display_indices


def _region_extent(a: float, b: float, to_x) -> Interval:
    """Map the half-open input interval ``[a, b)`` to the shaded x extent covering its cells."""
    if b <= a:
        msg = f"region end must exceed start, got [{a}, {b})"
        logger.error(msg)
        raise ValueError(msg)
    cells = to_x(np.asarray([a, b - 1]))
    return float(cells.min()) - 0.5, float(cells.max()) + 0.5


def _default_xlabel(origin: int | None, strand: Strand) -> str:
    label = "Input position (bp)" if origin is None else "Position from origin (bp)"
    return label if strand == "+" else f"{label}, reverse strand"


def _draw_logo(ax: plt.Axes, x: np.ndarray, scores: np.ndarray, indices: np.ndarray | None, scheme: dict) -> None:
    import logomaker

    if indices is not None:
        mask = np.zeros_like(scores)
        is_base = (indices >= 0) & (indices < NUM_BASES)
        mask[np.flatnonzero(is_base), indices[is_base]] = 1.0
        scores = scores * mask
    frame = pd.DataFrame(scores, columns=list(BASES), index=x)
    logomaker.Logo(frame, ax=ax, color_scheme=scheme, baseline_width=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_bars(ax: plt.Axes, x: np.ndarray, scores: np.ndarray, indices: np.ndarray, scheme: dict) -> None:
    is_base = (indices >= 0) & (indices < NUM_BASES)
    heights = np.where(is_base, scores[np.arange(len(x)), np.clip(indices, 0, NUM_BASES - 1)], 0.0)
    bar_colors = [
        scheme[IDX_TO_NUC[i]] if ok else NUCLEOTIDE_COLORS["N"] for i, ok in zip(indices, is_base, strict=True)
    ]
    ax.bar(x, heights, width=1.0, color=bar_colors, linewidth=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=scheme[base]) for base in BASES]
    ax.legend(handles, list(BASES), loc="upper right", ncol=4, handlelength=1.0, columnspacing=0.8)
