"""Publication style: rc settings, figure widths, axis styling, axes ownership and export.

Nothing here changes global Matplotlib state. Helpers that create their own figure draw inside
:func:`publication_style`; callers who want every figure styled opt in once with
``plt.style.use(PUBLICATION_RC)``.
"""

from __future__ import annotations

import functools
import inspect
import textwrap
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.artist import Artist
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.legend import Legend
from matplotlib.transforms import ScaledTranslation

from regrex.plotting.palettes import CATEGORY_COLORS, REGREX_COLORS, SEQUENTIAL_CMAP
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
    "font.sans-serif": ["Humor Sans", "Comic Neue", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.facecolor": REGREX_COLORS["cream"],
    "axes.facecolor": REGREX_COLORS["cream"],
    "savefig.facecolor": REGREX_COLORS["cream"],
    "text.color": REGREX_COLORS["ink"],
    "axes.labelcolor": REGREX_COLORS["ink"],
    "axes.edgecolor": REGREX_COLORS["ink"],
    "xtick.color": REGREX_COLORS["ink"],
    "ytick.color": REGREX_COLORS["ink"],
    "axes.linewidth": 1.8,
    "lines.linewidth": 2.4,
    "patch.linewidth": 1.8,
    "patch.edgecolor": REGREX_COLORS["ink"],
    "patch.force_edgecolor": True,
    "xtick.major.width": 1.8,
    "ytick.major.width": 1.8,
    "axes.grid": False,
    "path.sketch": (1.0, 110.0, 2.0),  # (scale, length, randomness) of the hand-drawn wobble
    "legend.frameon": False,
    "axes.prop_cycle": cycler(
        color=[
            REGREX_COLORS["rex_green"],
            REGREX_COLORS["guitar_blue"],
            REGREX_COLORS["guitar_red"],
            REGREX_COLORS["dark_green"],
            REGREX_COLORS["ink"],
        ]
    ),
}


class PlotBudgetWarning(UserWarning):
    """A plot was asked to draw more points than its readable or fast budget."""


@contextmanager
def publication_style(**overrides: Any) -> Iterator[None]:
    """Apply :data:`PUBLICATION_RC` (with *overrides*) to figures drawn inside the block.

    Helpers decorated with :func:`styled` do not reapply the base style inside an active block, so
    the *overrides* stay in force for everything they draw.
    """
    with _style_context({**PUBLICATION_RC, **overrides}):
        yield


_active_styles = 0  # depth of regrex style blocks currently applied; see style_active()


@functools.cache
def _installed_family(preferences: tuple[str, ...]) -> str:
    """Return the first of *preferences* that is installed, else matplotlib's bundled DejaVu Sans."""
    for family in preferences:
        try:
            findfont(FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
        return family
    return "DejaVu Sans"


def _pin_font_family(rc: dict[str, Any]) -> dict[str, Any]:
    """Replace a generic ``font.family`` alias in *rc* with the installed family it resolves to.

    Text created under the style then carries that concrete family, so a figure laid out inside a
    style block renders with the same font when a writer saves it after the block has ended. With
    the alias, matplotlib would re-resolve it against the ambient ``font.<alias>`` list at save
    time and a wider font could push wrapped legend labels past the canvas.
    """
    alias = rc.get("font.family")
    preferences = rc.get(f"font.{alias}") if isinstance(alias, str) else None
    if not preferences:
        return rc
    return {**rc, "font.family": [_installed_family(tuple(preferences))]}


@contextmanager
def _style_context(rc: dict[str, Any]) -> Iterator[None]:
    global _active_styles  # noqa: PLW0603 - explicit, process-wide drawing state like matplotlib's own rc
    with mpl.rc_context(_pin_font_family(rc)):
        _active_styles += 1
        try:
            yield
        finally:
            _active_styles -= 1


def style_active() -> bool:
    """Return whether a :func:`publication_style` or :func:`illustrated_style` block is active."""
    return _active_styles > 0


def styled[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Draw a helper under :func:`publication_style` when it creates its own figure.

    The style stays active for the whole call, so annotations, colour bars and legends drawn after
    the axes are created use the same fonts. A caller's own style block (including its overrides)
    is honoured and never reset, and caller-supplied ``ax``/``axes`` are drawn with the caller's
    rc settings.
    """
    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        bound = signature.bind_partial(*args, **kwargs).arguments
        owns_figure = bound.get("ax", bound.get("axes")) is None
        if owns_figure and not style_active():
            with publication_style():
                return func(*args, **kwargs)
        return func(*args, **kwargs)

    return wrapper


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
    with _style_context({**ILLUSTRATED_RC, **overrides}):
        yield


def resolve_axes(ax: plt.Axes | None, figsize: tuple[float, float]) -> tuple[plt.Figure, plt.Axes, bool]:
    """Return ``(figure, axes, owns_figure)``, creating a figure when *ax* is ``None``.

    The figure takes the active rc settings; public helpers are wrapped in :func:`styled`, which
    keeps :func:`publication_style` active while they draw.
    """
    if ax is not None:
        return cast(plt.Figure, ax.figure), ax, False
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


def legend_below(
    ax: plt.Axes,
    handles: Sequence[Artist] | None = None,
    labels: Sequence[str] | None = None,
    *,
    title: str | None = None,
    max_columns: int = 4,
    gap: float = 6.0,
    **legend_options: Any,
) -> Legend | None:
    """Place a horizontal, frameless legend centred under *ax*, clear of its tick labels and x label.

    Legends never sit on the data. The vertical offset is measured from the axis decorations when
    the canvas can render (rotated tick labels included) and estimated from the rc font sizes
    otherwise, so call it after the x label is set. Entries wrap after *max_columns*, and earlier
    when fewer columns fit the figure width, so the legend always lies inside the saved canvas.

    Args:
        ax: Axes whose handles (or *handles*/*labels*) are shown.
        handles: Explicit legend artists; defaults to the labelled artists of *ax*.
        labels: Labels for *handles*.
        title: Legend title.
        max_columns: Entries per row before wrapping.
        gap: Space between the axis decorations and the legend, in points.
        **legend_options: Further :meth:`matplotlib.axes.Axes.legend` options (``ncol`` overrides
            the column count).

    Returns:
        The legend, or ``None`` when there is nothing to show.
    """
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    elif labels is None or len(labels) != len(handles):
        msg = f"labels must match handles, got {0 if labels is None else len(labels)} for {len(handles)} handles"
        logger.error(msg)
        raise ValueError(msg)
    if not handles:
        return None
    fig = cast(plt.Figure, ax.figure)
    offset_points = _x_decoration_height_points(ax) + gap
    anchor_transform = ax.transAxes + ScaledTranslation(0, -offset_points / 72.0, fig.dpi_scale_trans)

    def make(columns: int) -> Legend:
        options: dict[str, Any] = {"ncol": columns, "frameon": False, **legend_options}
        return ax.legend(
            handles,
            labels,
            title=title,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            bbox_transform=anchor_transform,
            borderaxespad=0.0,
            **options,
        )

    columns = min(len(handles), max_columns)
    legend = make(columns)
    renderer = _renderer(fig)
    if "ncol" in legend_options or renderer is None:
        return legend
    centre = (ax.bbox.x0 + ax.bbox.x1) / 2  # the legend is centred under the axes
    available = 2 * min(centre, fig.bbox.width - centre) - 2 * gap / 72.0 * fig.dpi
    while columns > 1 and legend.get_window_extent(renderer).width > available:
        columns -= 1
        legend.remove()
        legend = make(columns)
    if legend.get_window_extent(renderer).width > available:
        _wrap_legend_labels(legend, [str(label) for label in labels], renderer, available)
    return legend


MIN_LABEL_WRAP_CHARACTERS = 8


def _wrap_legend_labels(legend: Legend, labels: Sequence[str], renderer: Any, available: float) -> None:
    """Break the labels of a one-column *legend* over several lines until it fits *available* pixels.

    Only line breaks are inserted, so every label keeps its full text (a long checkpoint path stays
    distinguishable). Wrapping stops at ``MIN_LABEL_WRAP_CHARACTERS`` per line.
    """
    texts = legend.get_texts()
    width_characters = max(len(label) for label in labels)
    while width_characters > MIN_LABEL_WRAP_CHARACTERS:
        extent = legend.get_window_extent(renderer).width
        if extent <= available:
            return
        estimate = int(width_characters * available / extent)
        width_characters = max(MIN_LABEL_WRAP_CHARACTERS, min(width_characters - 1, estimate))
        for text, label in zip(texts, labels, strict=True):
            lines = textwrap.wrap(label, width_characters, break_long_words=True, break_on_hyphens=False)
            text.set_text("\n".join(lines) or label)


def _warn_if_content_overflows(fig: plt.Figure, tolerance_points: float = 2.0) -> None:
    """Log a warning when an artist of *fig* extends beyond the canvas that :func:`export_figure` saves."""
    renderer = _renderer(fig)
    if renderer is None:
        return
    content = fig.get_tightbbox(renderer)  # in inches
    width, height = fig.get_size_inches()
    tolerance = tolerance_points / 72.0
    if (
        content.x0 < -tolerance
        or content.y0 < -tolerance
        or content.x1 > width + tolerance
        or content.y1 > height + tolerance
    ):
        logger.warning(
            "Figure content spans %.2f-%.2f x %.2f-%.2f in but the canvas is %.2f x %.2f in; the excess is cut off. "
            "Call fig.tight_layout(), shorten labels or export with a larger width/height.",
            content.x0,
            content.x1,
            content.y0,
            content.y1,
            width,
            height,
        )


def _renderer(fig: plt.Figure) -> Any | None:
    """Return the canvas renderer when the backend offers one without drawing (Agg-based canvases)."""
    try:
        return fig.canvas.get_renderer()  # type: ignore[attr-defined]
    except AttributeError:
        return None


def _x_decoration_height_points(ax: plt.Axes) -> float:
    """Height in points of the x tick marks, tick labels and x label hanging below *ax*."""
    fig = cast(plt.Figure, ax.figure)
    renderer = _renderer(fig)
    if renderer is not None:
        bbox = ax.xaxis.get_tightbbox(renderer)
        if bbox is not None:
            return max(0.0, ax.bbox.y0 - bbox.y0) / fig.dpi * 72.0
    params = ax.xaxis.get_tick_params(which="major")
    height = 0.0
    if params.get("labelbottom", True):
        tick_labels = ax.xaxis.get_ticklabels()
        label_size = (
            tick_labels[0].get_fontsize()
            if tick_labels
            else FontProperties(size=mpl.rcParams["xtick.labelsize"]).get_size_in_points()
        )
        height += (
            params.get("length", mpl.rcParams["xtick.major.size"])
            + params.get("pad", mpl.rcParams["xtick.major.pad"])
            + label_size
        )
    if ax.get_xlabel():
        height += ax.xaxis.labelpad + FontProperties(size=ax.xaxis.label.get_fontsize()).get_size_in_points()
    return height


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
    export at manuscript size; subplot layouts are re-fitted to the new canvas. The file has exactly
    the figure's size (``width * dpi`` pixels for PNG, ``width`` inches for PDF/SVG pages) whatever
    ``savefig.bbox`` the active style sets: nothing is cropped, so a column-width request yields a
    column-width figure. Content that still lies outside the canvas is reported with a warning
    rather than cut away silently. Vector formats ignore *dpi* except for rasterised artists.
    """
    stem = Path(stem)
    if width is not None or height is not None:
        current_w, current_h = fig.get_size_inches()
        fig.set_size_inches(width or current_w, height or current_h)
        if fig.axes and all(ax.get_subplotspec() is not None for ax in fig.axes):
            fig.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    _warn_if_content_overflows(fig)
    paths = []
    for fmt in formats:
        path = stem.with_suffix(f".{fmt}")
        with mpl.rc_context({"savefig.bbox": None}):  # a style's ``tight`` setting would crop the canvas
            fig.savefig(path, dpi=dpi, bbox_inches=None)
        paths.append(path)
    logger.info("Exported figure to %s", ", ".join(str(p) for p in paths))
    return paths
