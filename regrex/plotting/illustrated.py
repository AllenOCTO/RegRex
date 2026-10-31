"""Rex-style margin helpers: Professor Rex and a note beside a plot, never over it.

Decoration is opt-in. Use it with :func:`~regrex.plotting.style.illustrated_style` for documentation
explainers; the publication helpers never call it, and a figure stays complete without it.
"""

from __future__ import annotations

import textwrap
from importlib.resources import as_file, files
from importlib.resources.abc import Traversable
from typing import Literal

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from regrex.plotting.palettes import REGREX_COLORS
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

MarginSide = Literal["left", "right"]
RexPose = Literal["guide", "guitar", "compare", "held_out", "review", "tune", "edit", "samples"]
#: Packaged pixel-art poses and the kind of figure each one introduces. Rex never carries the
#: result himself; the plot does.
REX_POSES: dict[RexPose, str] = {
    "guide": "Rex with a pointer: explains what to read in a figure",
    "guitar": "Rex with the DNA guitar from the logo: title and introductory figures",
    "compare": "Rex between two results: model or cell-type comparisons",
    "held_out": "Rex guarding a taped-off box: training, validation and test boundaries",
    "review": "Rex writing on a clipboard: evaluation and metrics",
    "tune": "Rex turning a knob: training curves and hyperparameters",
    "edit": "Rex lifting one tile with tweezers: mutagenesis, variants and sequence design",
    "samples": "Rex carrying a tube tray: data loading and measurements",
}
_ASSETS = files("regrex.plotting") / "assets"
#: Press Start 2P (SIL Open Font License, licence packaged beside it): the pixel face of the RegRex
#: wordmark. Use it for a wordmark or a short title, never for axis text.
PIXEL_FONT = _ASSETS / "fonts" / "PressStart2P-Regular.ttf"
_STRIP_GAP = 0.015  # figure fraction between the plotting area and the margin strip
_MAX_IMAGE_HEIGHT = 0.45  # figure fraction; keeps Rex small on short, wide figures
_NOTE_PAD_EM = 0.6  # padding of the note box, in em
_CHAR_WIDTH_EM = 0.6  # average sans-serif glyph width used to fit the note to the strip
_MIN_WRAP = 8
_LABEL_SIZE_POINTS = 7.0  # pixel-font wordmark under Rex
_MARGIN = 0.02  # figure fraction kept free at the bottom of the strip


def rex_image(pose: RexPose = "guide") -> Traversable:
    """Return the packaged image for a Rex *pose* (see :data:`REX_POSES`)."""
    if pose not in REX_POSES:
        msg = f"Unknown Rex pose {pose!r}; choose one of {', '.join(REX_POSES)}"
        logger.error(msg)
        raise ValueError(msg)
    return _ASSETS / f"rex_{pose}.png"


def pixel_font(size: float = 9.0) -> FontProperties:
    """Font properties for the packaged pixel face, for a wordmark or a short figure title.

    Pixel glyphs are wide and lose their shape when small, so keep *size* at seven points or more
    and leave tick labels, axis labels and notes in the regular font.
    """
    with as_file(PIXEL_FONT) as path:
        return FontProperties(fname=str(path), size=size)


def add_margin_note(
    fig: plt.Figure,
    text: str,
    *,
    side: MarginSide = "right",
    width: float = 0.18,
    bottom: float = _MARGIN,
    wrap: int | None = None,
) -> plt.Axes:
    """Write a clipboard-style note in a margin strip beside the plotting area.

    The strip is reserved with ``fig.tight_layout(rect=...)``, so call this after the data axes are
    drawn. The note tells the reader what to look at; the figure must still make sense without it.

    Args:
        fig: Figure whose axes are squeezed to free the strip.
        text: Note text, wrapped to the strip width unless *wrap* is given.
        side: Which side of the figure holds the strip.
        width: Strip width as a fraction of the figure width.
        bottom: Bottom of the note as a figure fraction (above Rex when both are drawn).
        wrap: Characters per line; ``None`` fits the strip width at the legend font size.

    Returns:
        The axes holding the note.
    """
    _validate_strip(side, width)
    return _draw_note(fig, text, _reserve_strip(fig, side, width), width=width, bottom=bottom, wrap=wrap)


def _draw_note(fig: plt.Figure, text: str, x0: float, *, width: float, bottom: float, wrap: int | None) -> plt.Axes:
    font_points = FontProperties(size=plt.rcParams["legend.fontsize"]).get_size_in_points()
    if wrap is None:
        strip_points = width * fig.get_size_inches()[0] * 72.0 - 2 * _NOTE_PAD_EM * font_points
        wrap = max(_MIN_WRAP, int(strip_points / (_CHAR_WIDTH_EM * font_points)))
    note_ax = fig.add_axes((x0, bottom, width, max(0.05, 0.98 - bottom)))
    note_ax.set_axis_off()
    note_ax.text(
        0.5,
        0.0,
        textwrap.fill(text, wrap),
        ha="center",
        va="bottom",
        fontsize=font_points,
        linespacing=1.3,
        bbox={
            "boxstyle": f"round,pad={_NOTE_PAD_EM},rounding_size=0.9",
            "facecolor": REGREX_COLORS["paper_light"],
            "edgecolor": REGREX_COLORS["ink"],
            "linewidth": 1.6,
        },
    )
    return note_ax


def add_rex(
    fig: plt.Figure,
    *,
    pose: RexPose = "guide",
    note: str | None = None,
    label: str | None = "RegRex",
    side: MarginSide = "right",
    width: float = 0.18,
    wrap: int | None = None,
) -> list[plt.Axes]:
    """Put Professor Rex in a margin strip beside the plotting area, with an optional note above him.

    Use it on an introductory figure where Rex presents a result; keep dense multi-panel and
    publication figures undecorated. Rex never overlaps data, tick labels or legends because the
    strip is carved out of the figure with ``fig.tight_layout(rect=...)``.

    Args:
        fig: Figure to decorate, after its data axes are drawn.
        pose: Which packaged drawing to use; :data:`REX_POSES` says what each one introduces.
        note: Short text shown in a rounded note above Rex, like a speech bubble.
        label: Wordmark written under Rex in the pixel font; ``None`` leaves it out.
        side: Which side of the figure holds Rex.
        width: Strip width as a fraction of the figure width.
        wrap: Characters per note line; ``None`` fits the strip width.

    Returns:
        The added axes: the image axes, then the note axes when *note* is given.
    """
    _validate_strip(side, width)
    image = rex_image(pose)
    x0 = _reserve_strip(fig, side, width)
    fig_width, fig_height = fig.get_size_inches()
    label_height = 1.8 * _LABEL_SIZE_POINTS / 72.0 / fig_height if label else 0.0
    image_bottom = _MARGIN + label_height
    with as_file(image) as path:
        pixels = mpimg.imread(path)
    aspect = pixels.shape[1] / pixels.shape[0]  # width / height of the drawing
    image_height = min(width * fig_width / fig_height / aspect, _MAX_IMAGE_HEIGHT)
    image_width = image_height * fig_height / fig_width * aspect
    image_ax = fig.add_axes((x0 + (width - image_width) / 2, image_bottom, image_width, image_height))
    image_ax.imshow(pixels)
    image_ax.set_axis_off()
    if label:
        image_ax.text(
            0.5,
            -label_height / image_height,
            label,
            transform=image_ax.transAxes,
            ha="center",
            va="bottom",
            color=REGREX_COLORS["ink"],
            fontproperties=pixel_font(_LABEL_SIZE_POINTS),
        )
    added = [image_ax]
    if note:
        added.append(_draw_note(fig, note, x0, width=width, bottom=image_bottom + image_height + 0.03, wrap=wrap))
    return added


def _validate_strip(side: str, width: float) -> None:
    if side not in ("left", "right"):
        msg = f"side must be 'left' or 'right', got {side!r}"
        logger.error(msg)
        raise ValueError(msg)
    if not 0.05 <= width <= 0.5:
        msg = f"width must be a figure fraction between 0.05 and 0.5, got {width}"
        logger.error(msg)
        raise ValueError(msg)


def _reserve_strip(fig: plt.Figure, side: MarginSide, width: float) -> float:
    """Squeeze the figure's subplots away from *side* and return the strip's left edge."""
    rect = (0.0, 0.0, 1.0 - width - _STRIP_GAP, 1.0) if side == "right" else (width + _STRIP_GAP, 0.0, 1.0, 1.0)
    data_axes = [ax for ax in fig.axes if ax.get_subplotspec() is not None]
    if data_axes:
        fig.tight_layout(rect=rect)
    return 1.0 - width if side == "right" else 0.0
