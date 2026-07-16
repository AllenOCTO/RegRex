"""Tests for the bigWig-signal oracle model and its zoo dispatch."""

from __future__ import annotations

from pathlib import Path

import pyBigWig
import pytest
import torch
import yaml

from regrex.models.bigwig_signal import BigWigSignalModel
from regrex.models.model_zoo import _load_bigwig_manifest, load_model


def _write_bigwig(path: Path, entries: list[tuple[str, int, int, float]], chrom_length: int = 1000) -> Path:
    """Write a small single-chromosome bigWig from ``(chrom, start, end, value)`` intervals."""
    bw = pyBigWig.open(str(path), "w")
    bw.addHeader([("chr1", chrom_length)])
    chroms = [e[0] for e in entries]
    starts = [e[1] for e in entries]
    ends = [e[2] for e in entries]
    values = [e[3] for e in entries]
    bw.addEntries(chroms, starts, ends=ends, values=values)
    bw.close()
    return path


@pytest.fixture()
def two_track_model(tmp_path: Path) -> BigWigSignalModel:
    """A two-cell-type oracle: track_a peaks on [10,20), track_b is flat."""
    a = _write_bigwig(tmp_path / "track_a.bw", [("chr1", 0, 10, 1.0), ("chr1", 10, 20, 5.0), ("chr1", 20, 30, 2.0)])
    b = _write_bigwig(tmp_path / "track_b.bw", [("chr1", 0, 30, 3.0)])
    return BigWigSignalModel({"track_a": str(a), "track_b": str(b)})


class TestBigWigSignalModel:
    def test_target_names_preserve_order(self, two_track_model: BigWigSignalModel) -> None:
        assert two_track_model.target_names == ["track_a", "track_b"]
        assert two_track_model.num_tracks == 2

    def test_summarize_mean(self, two_track_model: BigWigSignalModel) -> None:
        # [0,30) mean of track_a = (1*10 + 5*10 + 2*10) / 30
        assert two_track_model.summarize("track_a", "chr1", 0, 30, "mean") == pytest.approx(80.0 / 30.0)
        assert two_track_model.summarize("track_b", "chr1", 0, 30, "mean") == pytest.approx(3.0)

    def test_summarize_max(self, two_track_model: BigWigSignalModel) -> None:
        assert two_track_model.summarize("track_a", "chr1", 0, 30, "max") == pytest.approx(5.0)
        assert two_track_model.summarize("track_b", "chr1", 0, 30, "max") == pytest.approx(3.0)

    def test_chrom_name_translation(self, two_track_model: BigWigSignalModel) -> None:
        # bigWig stores "chr1"; a "1" query should still resolve.
        assert two_track_model.summarize("track_a", "1", 10, 20, "max") == pytest.approx(5.0)

    def test_missing_chromosome_returns_none(self, two_track_model: BigWigSignalModel) -> None:
        assert two_track_model.summarize("track_a", "chrZ", 0, 10, "mean") is None

    def test_empty_interval_returns_none(self, two_track_model: BigWigSignalModel) -> None:
        assert two_track_model.summarize("track_a", "chr1", 20, 20, "mean") is None

    def test_invalid_summary_raises(self, two_track_model: BigWigSignalModel) -> None:
        with pytest.raises(ValueError, match="Unsupported bigWig summary"):
            two_track_model.summarize("track_a", "chr1", 0, 10, "median")

    def test_forward_paths_unsupported(self, two_track_model: BigWigSignalModel) -> None:
        with pytest.raises(NotImplementedError):
            two_track_model.forward(torch.zeros(1, 8))
        with pytest.raises(NotImplementedError):
            two_track_model.forward_onehot(torch.zeros(1, 8, 4))

    def test_empty_tracks_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            BigWigSignalModel({})

    def test_missing_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="track_a"):
            BigWigSignalModel({"track_a": str(tmp_path / "does_not_exist.bw")})

    def test_close_clears_handles(self, two_track_model: BigWigSignalModel) -> None:
        two_track_model.summarize("track_a", "chr1", 0, 10, "mean")
        assert two_track_model._handles
        two_track_model.close()
        assert not two_track_model._handles


class TestBigWigManifestLoading:
    def test_load_bigwig_manifest(self, tmp_path: Path) -> None:
        a = _write_bigwig(tmp_path / "a.bw", [("chr1", 0, 30, 1.0)])
        manifest = tmp_path / "tracks.yaml"
        manifest.write_text(yaml.safe_dump({"tracks": {"Astrocyte": str(a)}}))
        model = _load_bigwig_manifest(str(manifest))
        assert isinstance(model, BigWigSignalModel)
        assert model.target_names == ["Astrocyte"]

    def test_load_model_bigwig_prefix(self, tmp_path: Path) -> None:
        a = _write_bigwig(tmp_path / "a.bw", [("chr1", 0, 30, 1.0)])
        manifest = tmp_path / "tracks.yaml"
        manifest.write_text(yaml.safe_dump({"tracks": {"Astrocyte": str(a)}}))
        model = load_model(f"bigwig:{manifest}")
        assert isinstance(model, BigWigSignalModel)

    def test_missing_manifest_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="manifest not found"):
            _load_bigwig_manifest(str(tmp_path / "nope.yaml"))

    def test_manifest_without_tracks_raises(self, tmp_path: Path) -> None:
        manifest = tmp_path / "bad.yaml"
        manifest.write_text(yaml.safe_dump({"not_tracks": {}}))
        with pytest.raises(ValueError, match="non-empty 'tracks' mapping"):
            _load_bigwig_manifest(str(manifest))

    def test_registry_bigwig_source(self, tmp_path: Path) -> None:
        a = _write_bigwig(tmp_path / "a.bw", [("chr1", 0, 30, 1.0)])
        tracks_manifest = tmp_path / "tracks.yaml"
        tracks_manifest.write_text(yaml.safe_dump({"tracks": {"Astrocyte": str(a)}}))
        registry = tmp_path / "registry.yaml"
        registry.write_text(
            yaml.safe_dump(
                {
                    "BG-human-atac": {
                        "description": "ATAC oracle",
                        "architecture": "bigwig",
                        "source": "bigwig",
                        "path": str(tracks_manifest),
                    }
                }
            )
        )
        model = load_model("BG-human-atac", registry_path=registry)
        assert isinstance(model, BigWigSignalModel)
        assert model.target_names == ["Astrocyte"]
