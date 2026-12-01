"""Palette contracts: semantic colours, fixed-order categories and accessibility helpers."""

import colorsys

import pytest
from matplotlib.colors import to_rgb

from regrex.plotting import (
    CATEGORY_COLORS,
    NUCLEOTIDE_COLORS,
    category_colors,
    contrast_ratio,
    nucleotide_color_scheme,
    ordered_colors,
    simulate_color_vision_deficiency,
)


def test_cytosine_is_blue_and_every_base_prints_on_white():
    hue = colorsys.rgb_to_hls(*to_rgb(NUCLEOTIDE_COLORS["C"]))[0] * 360
    assert 200 <= hue <= 250  # blue hue band
    for base in "ACGTN":
        assert contrast_ratio(NUCLEOTIDE_COLORS[base]) >= 2.3


def test_category_colors_follow_fixed_order_and_never_cycle():
    mapping = category_colors(["glia", "neuron", "glia", "other"])
    assert list(mapping) == ["glia", "neuron", "other"]
    assert list(mapping.values()) == list(CATEGORY_COLORS[:3])
    with pytest.raises(ValueError, match="exceed"):
        category_colors([str(i) for i in range(len(CATEGORY_COLORS) + 1)])


def test_ordered_colors_fall_back_to_a_monotone_ramp_for_many_names():
    names = [f"ct{i}" for i in range(12)]
    mapping = ordered_colors(names)
    assert list(mapping) == names
    assert len(set(mapping.values())) == 12
    assert ordered_colors(["a", "b"]) == category_colors(["a", "b"])


def test_nucleotide_scheme_applies_overrides_and_drops_n():
    scheme = nucleotide_color_scheme({"G": "#123456"})
    assert set(scheme) == set("ACGT")
    assert scheme["G"] == "#123456"
    assert scheme["C"] == NUCLEOTIDE_COLORS["C"]


@pytest.mark.parametrize("kind", ["protan", "deutan", "tritan"])
def test_color_vision_simulation_returns_valid_hex_and_keeps_grey(kind):
    simulated = simulate_color_vision_deficiency(["#808080", NUCLEOTIDE_COLORS["A"]], kind)
    assert all(value.startswith("#") and len(value) == 7 for value in simulated)
    grey = to_rgb(simulated[0])
    assert max(grey) - min(grey) < 0.03


def test_contrast_ratio_matches_wcag_extremes():
    assert contrast_ratio("#000000") == pytest.approx(21.0)
    assert contrast_ratio("#ffffff") == pytest.approx(1.0)
