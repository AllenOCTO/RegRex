"""Tests for genomic region visualization helpers."""

import numpy as np
import pytest
from omegaconf import OmegaConf

# ---------------------------------------------------------------------------
# _determine_tracks
# ---------------------------------------------------------------------------


def _minimal_viz_cfg(**overrides):
    cfg = OmegaConf.create(
        {
            "show_target": True,
            "show_prediction": True,
            "show_attribution": False,
            "show_genes": False,
            "show_enhancers": False,
            "show_ccres": True,
        }
    )
    for k, v in overrides.items():
        OmegaConf.update(cfg, k, v)
    return cfg


class TestDetermineTracksCustomSignals:
    def test_empty_bigwig_signals_adds_no_tracks(self):
        from enhancerdesigner.interpretation.genomic.visualization import _determine_tracks

        viz_cfg = _minimal_viz_cfg()
        tracks = _determine_tracks(viz_cfg, None, [], [], None, bigwig_signals=[])
        assert not any(t.startswith("bigwig_signal_") for t in tracks)

    def test_none_bigwig_signals_adds_no_tracks(self):
        from enhancerdesigner.interpretation.genomic.visualization import _determine_tracks

        viz_cfg = _minimal_viz_cfg()
        tracks = _determine_tracks(viz_cfg, None, [], [], None, bigwig_signals=None)
        assert not any(t.startswith("bigwig_signal_") for t in tracks)

    def test_single_bigwig_signal_adds_one_track(self):
        from enhancerdesigner.interpretation.genomic.visualization import _determine_tracks

        viz_cfg = _minimal_viz_cfg()
        bigwig_signals = [("ATAC-seq", np.zeros(10), "steelblue")]
        tracks = _determine_tracks(viz_cfg, None, [], [], None, bigwig_signals=bigwig_signals)
        assert "bigwig_signal_0" in tracks

    def test_multiple_bigwig_signals_add_indexed_tracks(self):
        from enhancerdesigner.interpretation.genomic.visualization import _determine_tracks

        viz_cfg = _minimal_viz_cfg()
        bigwig_signals = [
            ("ATAC-seq", np.zeros(10), "steelblue"),
            ("H3K27ac", np.zeros(10), "darkorange"),
        ]
        tracks = _determine_tracks(viz_cfg, None, [], [], None, bigwig_signals=bigwig_signals)
        assert "bigwig_signal_0" in tracks
        assert "bigwig_signal_1" in tracks

    def test_default_bigwig_signals_omitted_preserves_backward_compat(self):
        """Calling _determine_tracks without bigwig_signals arg works as before."""
        from enhancerdesigner.interpretation.genomic.visualization import _determine_tracks

        viz_cfg = _minimal_viz_cfg()
        tracks = _determine_tracks(viz_cfg, None, [], [], None)
        assert not any(t.startswith("bigwig_signal_") for t in tracks)


# ---------------------------------------------------------------------------
# plot_genomic_region with bigwig_signals
# ---------------------------------------------------------------------------


def _minimal_plot_cfg(bin_size: int = 1):
    return OmegaConf.create(
        {
            "model": {"bin_size": bin_size},
            "genomic_region": {
                "visualization": {
                    "output_file": "genomic_region_plot.png",
                    "dpi": 72,
                    "figsize_width": 8,
                    "figsize_per_track": 1.5,
                    "show_target": False,
                    "show_prediction": True,
                    "show_attribution": False,
                    "show_genes": False,
                    "show_enhancers": False,
                    "show_flanking_grey": False,
                    "plot_start": None,
                    "plot_end": None,
                    "gene_track": {"show_gene_names": True, "font_size": 8, "max_gene_name_length": 20},
                    "attribution_track": {"plot_type": "line", "color": "purple"},
                }
            },
        }
    )


class TestPlotGenomicRegionCustomSignals:
    def test_bigwig_signal_track_renders_without_error(self, tmp_path):
        from enhancerdesigner.interpretation.genomic.visualization import plot_genomic_region

        n_bins = 20
        cfg = _minimal_plot_cfg(bin_size=1)
        bigwig_signals = [("ATAC-seq", np.ones(n_bins) * 0.5, "steelblue")]

        plot_genomic_region(
            chrom="chr1",
            start=0,
            end=n_bins,
            predictions=np.ones(n_bins),
            targets_full=np.zeros(n_bins),
            attributions=None,
            genes=[],
            cfg=cfg,
            output_dir=tmp_path,
            bigwig_signals=bigwig_signals,
        )
        assert (tmp_path / "genomic_region_plot.png").exists()

    def test_multiple_bigwig_signal_tracks_render(self, tmp_path):
        from enhancerdesigner.interpretation.genomic.visualization import plot_genomic_region

        n_bins = 20
        cfg = _minimal_plot_cfg(bin_size=1)
        bigwig_signals = [
            ("ATAC-seq", np.ones(n_bins) * 0.3, "steelblue"),
            ("H3K27ac", np.ones(n_bins) * 0.7, "darkorange"),
        ]

        plot_genomic_region(
            chrom="chr1",
            start=0,
            end=n_bins,
            predictions=np.ones(n_bins),
            targets_full=np.zeros(n_bins),
            attributions=None,
            genes=[],
            cfg=cfg,
            output_dir=tmp_path,
            bigwig_signals=bigwig_signals,
        )
        assert (tmp_path / "genomic_region_plot.png").exists()

    def test_no_bigwig_signals_backward_compat(self, tmp_path):
        """Omitting bigwig_signals produces the same output as before."""
        from enhancerdesigner.interpretation.genomic.visualization import plot_genomic_region

        n_bins = 20
        cfg = _minimal_plot_cfg(bin_size=1)

        plot_genomic_region(
            chrom="chr1",
            start=0,
            end=n_bins,
            predictions=np.ones(n_bins),
            targets_full=np.zeros(n_bins),
            attributions=None,
            genes=[],
            cfg=cfg,
            output_dir=tmp_path,
        )
        assert (tmp_path / "genomic_region_plot.png").exists()


# ---------------------------------------------------------------------------
# _draw_bigwig_signal_track
# ---------------------------------------------------------------------------


class TestDrawBigwigSignalTrack:
    def test_mismatched_lengths_raises(self):
        """Mismatched values/bin_centers lengths raise ValueError with a clear message."""
        import matplotlib.pyplot as plt

        from enhancerdesigner.interpretation.genomic.visualization import _draw_bigwig_signal_track

        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="ATAC-seq"):
            _draw_bigwig_signal_track(ax, np.zeros(10), np.zeros(5), "ATAC-seq", "steelblue", 0, 10)
        plt.close(fig)
