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
