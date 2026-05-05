"""Visualisation utilities for contribution / attribution scores."""

from __future__ import annotations

from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

NUC_COLORS = {"A": "#009e73", "C": "#0072b2", "G": "#f0e442", "T": "#d55e00"}
IDX_TO_NUC = {0: "A", 1: "C", 2: "G", 3: "T"}


def plot_contribution_scores(
    scores: np.ndarray,
    seq_indices: np.ndarray | None = None,
    *,
    style: str = "logo",
    title: str = "",
    colors: dict[str, str] | None = None,
    figsize: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Plot contribution scores as a sequence logo or bar chart.

    Parameters
    ----------
    scores
        Contribution scores, shape ``(L, 4)``.  Columns correspond to
        A, C, G, T (the standard integer-encoding order).
    seq_indices
        Integer-encoded sequence ``(L,)`` (A=0 C=1 G=2 T=3).
        Required when ``style="bar"`` (only the observed nucleotide is
        drawn per position).  Optional for ``style="logo"`` — when
        provided, only the observed nucleotide is shown at each position;
        when omitted, all four nucleotides are stacked (full logo).
    style
        ``"logo"`` (default) for letter-based sequence logo via
        *logomaker*, or ``"bar"`` for a coloured bar chart.
    title
        Plot title.
    colors
        Nucleotide → hex colour mapping.  Defaults to a colour-blind
        friendly palette (Okabe–Ito).
    figsize
        ``(width, height)`` in inches.  Sensible defaults are chosen
        based on sequence length if omitted.
    ax
        Existing axes to draw on.  A new figure is created when *None*.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if style not in ("logo", "bar"):
        msg = f"style must be 'logo' or 'bar', got {style!r}"
        logger.error(msg)
        raise ValueError(msg)

    if scores.ndim != 2 or scores.shape[1] != 4:
        msg = f"scores must have shape (L, 4), got {scores.shape}"
        logger.error(msg)
        raise ValueError(msg)

    colors = colors or NUC_COLORS

    if style == "logo":
        return _plot_logo(scores, seq_indices, title=title, colors=colors, figsize=figsize, ax=ax)
    return _plot_bars(scores, seq_indices, title=title, colors=colors, figsize=figsize, ax=ax)


def _plot_logo(
    scores: np.ndarray,
    seq_indices: np.ndarray | None,
    *,
    title: str,
    colors: dict[str, str],
    figsize: tuple[float, float] | None,
    ax: plt.Axes | None,
) -> plt.Figure:
    import logomaker

    L = scores.shape[0]
    df = pd.DataFrame(scores, columns=list("ACGT"))

    if seq_indices is not None:
        # Zero-out all nucleotides except the observed one per position
        mask = np.zeros_like(scores)
        for pos in range(L):
            nuc_idx = int(seq_indices[pos])
            if 0 <= nuc_idx <= 3:
                mask[pos, nuc_idx] = 1.0
        df = pd.DataFrame(scores * mask, columns=list("ACGT"))

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize or (max(L * 0.06, 8), 2.5))
    else:
        fig = cast(plt.Figure, ax.figure)

    logomaker.Logo(df, ax=ax, color_scheme=colors)

    ax.set_xlim(-0.5, L - 0.5)
    ax.set_xlabel("Position (bp)")
    ax.set_ylabel("Contribution score")
    ax.axhline(0, color="black", linewidth=0.5)
    if title:
        ax.set_title(title, fontsize=11)

    if own_fig:
        fig.tight_layout()
    return fig


def _plot_bars(
    scores: np.ndarray,
    seq_indices: np.ndarray | None,
    *,
    title: str,
    colors: dict[str, str],
    figsize: tuple[float, float] | None,
    ax: plt.Axes | None,
) -> plt.Figure:
    L = scores.shape[0]

    if seq_indices is None:
        msg = "seq_indices is required for style='bar'"
        logger.error(msg)
        raise ValueError(msg)

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize or (max(L * 0.06, 8), 2.5))
    else:
        fig = cast(plt.Figure, ax.figure)

    for pos in range(L):
        nuc = IDX_TO_NUC.get(int(seq_indices[pos]), "N")
        val = scores[pos, int(seq_indices[pos])] if nuc != "N" else 0.0
        color = colors.get(nuc, NUC_COLORS.get(nuc, "grey"))
        ax.bar(pos, val, width=1.0, color=color, edgecolor="none")

    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlim(-0.5, L - 0.5)
    ax.set_xlabel("Position (bp)")
    ax.set_ylabel("Contribution score")
    if title:
        ax.set_title(title, fontsize=11)

    # Legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors.get(n, NUC_COLORS[n])) for n in "ACGT"]
    ax.legend(handles, list("ACGT"), loc="upper right", frameon=False, fontsize=9)

    if own_fig:
        fig.tight_layout()
    return fig
