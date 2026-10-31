"""Semantic colour mappings shared by every RegRex figure.

Three kinds of colour are kept apart on purpose:

* **Nucleotide colours** identify a displayed base (logos, per-base bars).
* **Category colours** identify a series such as a cell type or a model, assigned in a fixed order
  and never cycled.
* **Colour maps** encode numbers: one perceptually ordered map for magnitudes and one centred
  diverging map for signed effects.

Externally defined palettes (for example the ENCODE cCRE colours) stay with their owner module.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal

import matplotlib as mpl
import numpy as np
from matplotlib.colors import to_hex, to_rgb

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Nucleotide colours; ``C`` stays blue everywhere. Hues follow the common logo convention
#: (A green, C blue, G yellow, T red) in softened tones that still print: every colour has a
#: contrast ratio of at least 2.4 against white and the smallest pairwise separation under
#: protan, deutan and tritan simulation is 21 CIE76 units. ``N`` is a neutral grey.
NUCLEOTIDE_COLORS: dict[str, str] = {"A": "#22a884", "C": "#3a6fb0", "G": "#d4a017", "T": "#d9603b", "N": "#9a9a9a"}

#: Fixed-order categorical palette (Okabe–Ito without its yellow, then grey and black).
CATEGORY_COLORS: tuple[str, ...] = (
    "#0072b2",  # blue
    "#e69f00",  # orange
    "#009e73",  # bluish green
    "#cc79a7",  # reddish purple
    "#56b4e9",  # sky blue
    "#d55e00",  # vermilion
    "#999999",  # grey
    "#000000",  # black
)

#: Colours with a fixed biological or statistical meaning that recur across figures.
SIGNAL_COLORS: dict[str, str] = {
    "observed": "#5d6d7e",  # measured / target signal: slate grey-blue underlay
    "predicted": "#0072b2",  # model prediction
    "reference": "#0072b2",  # reference allele / wild type
    "alternative": "#d55e00",  # alternative allele
    "positive": "#b2182b",  # positive signed effect (RdBu end)
    "negative": "#2166ac",  # negative signed effect (RdBu end)
    "conservation": "#009e73",
    "highlight": "#e69f00",  # highlighted subset or window
    "shade": "#9a9a9a",  # neutral shaded region
    "neutral": "#4d4d4d",  # single-series marks with no category meaning
}

#: RegRex brand colours for figures that should match the documentation artwork. The paper, ink and
#: green values follow the visual-identity table in ``docs/contributing/editing-docs.md``; the
#: DNA-guitar accents are sampled from the logo. They frame figures and never encode data.
BRAND_COLORS: dict[str, str] = {
    "rex_green": "#4b8028",
    "dark_green": "#315133",
    "light_green": "#5f8442",
    "cream": "#fcedcd",  # paper background
    "paper_light": "#fff8ea",  # light open space, notes
    "coat": "#fbe7bc",
    "coat_shadow": "#d8c698",  # quiet borders
    "ink": "#090b0a",
    "guitar_yellow": "#e2b537",
    "guitar_blue": "#315c93",
    "guitar_red": "#b33023",
}

#: Perceptually ordered map for magnitudes (counts, signal, probabilities).
SEQUENTIAL_CMAP = "viridis"
#: Centred diverging map for signed values (differences, correlations, z-scores).
DIVERGING_CMAP = "RdBu_r"

ColorVisionDeficiency = Literal["protan", "deutan", "tritan"]

# Machado, Oliveira & Fernandes (2009) severity-1 matrices in linear sRGB.
_CVD_MATRICES: dict[str, np.ndarray] = {
    "protan": np.array(
        [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]
    ),
    "deutan": np.array(
        [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]
    ),
    "tritan": np.array(
        [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]
    ),
}


def category_colors(names: Iterable[str]) -> dict[str, str]:
    """Return a fixed-order colour for each distinct name in *names*.

    Raises:
        ValueError: when more than ``len(CATEGORY_COLORS)`` distinct names are given. Fold the
            remainder into one "other" category or use small multiples instead of cycling colours.
    """
    distinct = list(dict.fromkeys(names))
    if len(distinct) > len(CATEGORY_COLORS):
        msg = (
            f"{len(distinct)} categories exceed the {len(CATEGORY_COLORS)} fixed category colours; "
            "group the rest as 'other' or use small multiples."
        )
        logger.error(msg)
        raise ValueError(msg)
    return dict(zip(distinct, CATEGORY_COLORS, strict=False))


def colors_for_labels(colors: Sequence[str] | str | None, labels: Sequence[str], *, fallback: str) -> list[str]:
    """Return one colour per label: *colors* as given (a single colour repeats), else the category
    palette, else *fallback* for every label when there are too many categories."""
    if isinstance(colors, str):
        return [colors] * len(labels)
    if colors is not None:
        if len(colors) != len(labels):
            msg = f"colors ({len(colors)}) must match the number of labels ({len(labels)})"
            logger.error(msg)
            raise ValueError(msg)
        return list(colors)
    try:
        mapping = category_colors(labels)
    except ValueError:
        return [fallback] * len(labels)
    return [mapping[label] for label in labels]


def ordered_colors(names: Iterable[str]) -> dict[str, str]:
    """Return :func:`category_colors` when the names fit, else evenly spaced samples of the
    sequential map in the given order.

    More than ``len(CATEGORY_COLORS)`` series cannot be told apart by hue alone; the fallback keeps
    a monotone order (first name darkest) and callers must label every series.
    """
    distinct = list(dict.fromkeys(names))
    if len(distinct) <= len(CATEGORY_COLORS):
        return category_colors(distinct)
    logger.info("%d categories exceed the fixed palette; sampling %s in order", len(distinct), SEQUENTIAL_CMAP)
    colormap = mpl.colormaps[SEQUENTIAL_CMAP]
    samples = np.linspace(0.0, 0.9, len(distinct))
    return {name: to_hex(colormap(value)) for name, value in zip(distinct, samples, strict=True)}


def nucleotide_color_scheme(colors: dict[str, str] | None = None) -> dict[str, str]:
    """Return the ``A``/``C``/``G``/``T`` colours for logomaker, with caller overrides applied."""
    scheme = dict(NUCLEOTIDE_COLORS)
    if colors:
        scheme.update(colors)
    return {base: scheme[base] for base in "ACGT"}


def _to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _from_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)


def simulate_color_vision_deficiency(colors: Sequence[str], kind: ColorVisionDeficiency) -> list[str]:
    """Return *colors* as seen with a full-severity *kind* deficiency (Machado et al. 2009)."""
    matrix = _CVD_MATRICES[kind]
    return [to_hex(tuple(_from_linear(matrix @ _to_linear(np.asarray(to_rgb(color)))).tolist())) for color in colors]


def contrast_ratio(color: str, background: str = "#ffffff") -> float:
    """Return the WCAG contrast ratio between *color* and *background*."""
    weights = np.array([0.2126, 0.7152, 0.0722])

    def luminance(value: str) -> float:
        return float(weights @ _to_linear(np.asarray(to_rgb(value))))

    lighter, darker = sorted((luminance(color), luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)
