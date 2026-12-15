"""Direct genomic plotting with visualization settings and synthetic signals."""

from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from regrex.interpretation.genomic import visualization


@pytest.mark.parametrize("bin_size", [None, 16], ids=["default-bin-size", "explicit-bin-size"])
def test_plot_genomic_region_accepts_direct_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bin_size: int | None
) -> None:
    preset = Path(__file__).resolve().parents[2] / "conf" / "method" / "genomic_region.yaml"
    viz_cfg = OmegaConf.load(preset).visualization
    viz_cfg.show_target = False
    viz_cfg.dpi = 60
    figures = []
    savefig = visualization.plt.savefig

    def save_figure(path: Path, *, dpi: int, bbox_inches: str) -> None:
        assert dpi == viz_cfg.dpi
        figures.append(visualization.plt.gcf())
        savefig(path, dpi=dpi, bbox_inches=bbox_inches)

    monkeypatch.setattr(visualization.plt, "savefig", save_figure)
    expected_bin_size = 128 if bin_size is None else bin_size
    start = 1000
    result = visualization.plot_genomic_region(
        chrom="chr1",
        start=start,
        end=start + 8 * expected_bin_size,
        predictions=np.array([1.0, 3.0, 2.0, 4.0]),
        targets_full=np.zeros(8),
        attributions=None,
        genes=[],
        phylop_scores=None,
        viz_cfg=viz_cfg,
        output_dir=tmp_path,
        **({} if bin_size is None else {"bin_size": bin_size}),
    )

    assert result is None
    assert (tmp_path / viz_cfg.output_file).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert len(figures) == 1
    figure = figures[0]
    assert len(figure.axes) == 1
    assert figure.axes[0].get_ylabel() == "Prediction"
    vertices = figure.axes[0].collections[0].get_paths()[0].vertices
    np.testing.assert_allclose(np.unique(vertices[:, 0]), start + np.array([2.5, 3.5, 4.5, 5.5]) * expected_bin_size)
    np.testing.assert_allclose(figure.get_size_inches(), [viz_cfg.figsize_width, viz_cfg.figsize_per_track])


def test_compute_coordinates_follow_the_model_bin_grid() -> None:
    """2048 bp / 128 bp with 7 predicted bins: output bins [4, 11) start at bp 512, not 576."""
    coords = visualization._compute_coordinates(1000, 3048, 128, np.ones(7), None)
    assert coords["pred_start"] == 1512
    assert coords["pred_end"] == 1512 + 7 * 128
    np.testing.assert_allclose(coords["pred_bin_centers"][0], 1512 + 64)


def _variant_figure(window_end: int) -> visualization.plt.Figure:
    """Plot four 10 bp output bins with the variant at window position 50."""
    return visualization.plot_variant_effect(
        chrom="chr1",
        window_start=1000,
        window_end=window_end,
        var_pos=50,
        ref_base="A",
        alt_allele="G",
        wt_bins=np.zeros(4),
        alt_bins=np.array([0.0, 0.0, 1.0, 0.0]),
        bin_size=10,
        dpi=60,
    )


def test_variant_effect_tracks_are_centred_in_a_cropped_window() -> None:
    # A 100 bp window predicted as four 10 bp bins leaves 30 bp uncropped on each side, as Enformer
    # crops its output; the bins cover 1030-1070 and the changed bin holds the variant at 1050.
    fig = _variant_figure(window_end=1100)
    wt_line = fig.axes[0].lines[0]
    np.testing.assert_array_equal(wt_line.get_xdata(), [1035.0, 1045.0, 1055.0, 1065.0])
    visualization.plt.close(fig)


def test_variant_effect_bins_follow_the_model_bin_grid() -> None:
    # 2,048 bp as sixteen 128 bp bins, seven kept: the model crops bins 4-10 (512-1408 bp), so the
    # first centre is 576 bp in, not the 640 bp a base-pair crop would give.
    fig = visualization.plot_variant_effect(
        chrom="chr1",
        window_start=0,
        window_end=2048,
        var_pos=1024,
        ref_base="A",
        alt_allele="G",
        wt_bins=np.zeros(7),
        alt_bins=np.zeros(7),
        bin_size=128,
        dpi=60,
    )
    assert fig.axes[0].lines[0].get_xdata()[0] == 576
    visualization.plt.close(fig)


@pytest.mark.parametrize(
    ("content_length", "expected_x", "expected_y"),
    [(37, [20, 30, 30, 37], [1, 1, 2, 2]), (9, [], [])],
)
def test_variant_effect_draws_only_profile_bins_overlapping_the_contig(content_length, expected_x, expected_y):
    # The 80 bp model crops eight 10 bp bins to four: the first retained interval is [20, 30).
    fig = visualization.plot_variant_effect(
        chrom="chrShort",
        window_start=0,
        window_end=content_length,
        input_length=80,
        var_pos=4,
        ref_base="A",
        alt_allele="G",
        wt_bins=np.array([1, 2, 300, 400]),
        alt_bins=np.zeros(4),
        bin_size=10,
        plot_end=80,
    )
    wt = fig.axes[0]
    np.testing.assert_array_equal(wt.lines[0].get_xdata(), expected_x)
    np.testing.assert_array_equal(wt.lines[0].get_ydata(), expected_y)
    assert wt.get_xlim() == (0, content_length)
    assert wt.get_ylim()[1] < 3
    visualization.plt.close(fig)


def test_variant_effect_rejects_bins_wider_than_the_window() -> None:
    with pytest.raises(ValueError, match="do not fit"):
        _variant_figure(window_end=1030)


def test_genomic_title_keeps_cell_type_and_output_region() -> None:
    title = visualization._format_genomic_title(
        "chr7", 0, 196_608, 40_960, 155_648, "Microglia", 0, 196_608, OmegaConf.create({})
    )
    assert title == "Microglia: chr7:41k-155.6k"
