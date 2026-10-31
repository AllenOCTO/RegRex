"""Publication style: rc settings, figure widths, axis styling, axes ownership and export.

Nothing here changes global Matplotlib state. Helpers that create their own figure draw inside
:func:`publication_style`; callers who want every figure styled opt in once with
``plt.style.use(PUBLICATION_RC)``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

from regrex.plotting.palettes import BRAND_COLORS, CATEGORY_COLORS, SEQUENTIAL_CMAP
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Single- and double-column figure widths in inches (typical journal limits).
COLUMN_WIDTH = 3.5
DOUBLE_COLUMN_WIDTH = 7.2

#: Drawing budgets above which helpers emit :class:`PlotBudgetWarning`.
MAX_SCATTER_POINTS = 50_000
MAX_LOGO_POSITIONS = 2_000
MAX_TRACK_POINTS = 200_000
MAX_HEATMAP_CELLS = 250_000

#: The shared style. Fonts are sized for a 3.5–7.2 inch figure read at print size.
PUBLICATION_RC: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.titlelocation": "left",
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.title_fontsize": 7,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.0,
    "patch.linewidth": 0.0,
    "axes.prop_cycle": cycler(color=CATEGORY_COLORS),
    "image.cmap": SEQUENTIAL_CMAP,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,  # embed TrueType so text stays editable in vector editors
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


#: The illustrated RegRex look for documentation introductions and workflow explainers: cream paper,
#: thick near-black hand-inked lines, slightly wobbly paths and the brand greens first in the cycle.
#: Numbers drawn in this style are still drawn from data; only the rendering changes.
ILLUSTRATED_RC: dict[str, Any] = {
    **PUBLICATION_RC,
    "font.family": "sans-serif",
    "font.sans-serif": ["Humor Sans", "Comic Neue", "xkcd Script", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.facecolor": BRAND_COLORS["cream"],
    "axes.facecolor": BRAND_COLORS["cream"],
    "savefig.facecolor": BRAND_COLORS["cream"],
    "text.color": BRAND_COLORS["ink"],
    "axes.labelcolor": BRAND_COLORS["ink"],
    "axes.edgecolor": BRAND_COLORS["ink"],
    "xtick.color": BRAND_COLORS["ink"],
    "ytick.color": BRAND_COLORS["ink"],
    "axes.linewidth": 1.8,
    "lines.linewidth": 2.4,
    "patch.linewidth": 1.8,
    "patch.edgecolor": BRAND_COLORS["ink"],
    "patch.force_edgecolor": True,
    "xtick.major.width": 1.8,
    "ytick.major.width": 1.8,
    "axes.grid": False,
    "path.sketch": (1.0, 110.0, 2.0),  # (scale, length, randomness) of the hand-drawn wobble
    "axes.prop_cycle": cycler(
        color=[BRAND_COLORS["rex_green"], BRAND_COLORS["purple"], BRAND_COLORS["dark_green"], "#d55e00", "#0072b2"]
    ),
}


class PlotBudgetWarning(UserWarning):
    """A plot was asked to draw more points than its readable or fast budget."""


@contextmanager
def publication_style(**overrides: Any) -> Iterator[None]:
    """Apply :data:`PUBLICATION_RC` (with *overrides*) to figures created inside the block."""
    with mpl.rc_context({**PUBLICATION_RC, **overrides}):
        yield


FONT_RC_KEYS = (
    "font.size",
    "axes.titlesize",
    "axes.labelsize",
    "xtick.labelsize",
    "ytick.labelsize",
    "legend.fontsize",
    "legend.title_fontsize",
)


def font_scale_rc(width: float, base_width: float = DOUBLE_COLUMN_WIDTH) -> dict[str, float]:
    """Return rc overrides that scale the publication font sizes with a figure wider than *base_width*.

    Browser-style multi-track figures are often drawn far wider than a journal column; scaling the
    fonts keeps them legible at the same relative size instead of shrinking to print size.
    Figures narrower than *base_width* keep the publication sizes.
    """
    factor = max(1.0, float(width) / base_width)
    return {key: PUBLICATION_RC[key] * factor for key in FONT_RC_KEYS}


@contextmanager
def illustrated_style(**overrides: Any) -> Iterator[None]:
    """Apply :data:`ILLUSTRATED_RC` (with *overrides*) to figures created inside the block.

    Use it for explainer figures beside the publication style, never instead of it for results.
    """
    with mpl.rc_context({**ILLUSTRATED_RC, **overrides}):
        yield


def resolve_axes(ax: plt.Axes | None, figsize: tuple[float, float]) -> tuple[plt.Figure, plt.Axes, bool]:
    """Return ``(figure, axes, owns_figure)``, creating a styled figure when *ax* is ``None``."""
    if ax is not None:
        return cast(plt.Figure, ax.figure), ax, False
    with publication_style():
        fig, new_ax = plt.subplots(figsize=figsize)
    return fig, new_ax, True


def style_axis(ax: plt.Axes, *, grid: bool = True, bottom_spine: bool = False) -> None:
    """Give a signal axis the shared look: no top/right spine, optional faint y-grid, no x ticks.

    Font sizes are left to the figure's rc settings so the same call fits every layout.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(bottom_spine)
    if grid:
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.tick_params(axis="x", length=0)


def check_point_budget(count: int, limit: int, what: str) -> bool:
    """Warn with :class:`PlotBudgetWarning` when *count* exceeds *limit*; return ``True`` if it does."""
    if count <= limit:
        return False
    message = (
        f"{what}: {count:,} points exceed the {limit:,}-point budget; the figure will be slow and hard to read. "
        "Aggregate, subsample or crop the input, or raise the limit deliberately."
    )
    logger.warning(message)
    warnings.warn(message, PlotBudgetWarning, stacklevel=3)
    return True


def export_figure(
    fig: plt.Figure,
    stem: str | Path,
    *,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
    width: float | None = None,
    height: float | None = None,
) -> list[Path]:
    """Save *fig* once per format as ``<stem>.<format>`` and return the written paths.

    *width*/*height* (inches) resize the figure first, so a tutorial can draw at screen size and
    export at manuscript size. Vector formats ignore *dpi* except for rasterised artists.
    """
    stem = Path(stem)
    if width is not None or height is not None:
        current_w, current_h = fig.get_size_inches()
        fig.set_size_inches(width or current_w, height or current_h)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = stem.with_suffix(f".{fmt}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    logger.info("Exported figure to %s", ", ".join(str(p) for p in paths))
    return paths
