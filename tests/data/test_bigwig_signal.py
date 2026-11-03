"""Tests for the bigWig-signal reader and its score-source dispatch."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pyBigWig
import pytest
import yaml

from regrex.data.preparation.bigwig_signal import BigWigSignalReader, load_bigwig_reader
from regrex.evaluation.score_source import BigWigScoreSource, SequenceScoreSource, build_score_source
from regrex.models.base import BaseModel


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
def two_track_reader(tmp_path: Path) -> BigWigSignalReader:
    """A two-cell-type reader: track_a peaks on [10,20), track_b is flat."""
    a = _write_bigwig(tmp_path / "track_a.bw", [("chr1", 0, 10, 1.0), ("chr1", 10, 20, 5.0), ("chr1", 20, 30, 2.0)])
    b = _write_bigwig(tmp_path / "track_b.bw", [("chr1", 0, 30, 3.0)])
    return BigWigSignalReader({"track_a": str(a), "track_b": str(b)})


class TestBigWigSignalReader:
    def test_track_names_preserve_order(self, two_track_reader: BigWigSignalReader) -> None:
        assert two_track_reader.track_names == ["track_a", "track_b"]
        assert two_track_reader.num_tracks == 2

    def test_summarize_mean(self, two_track_reader: BigWigSignalReader) -> None:
        # [0,30) mean of track_a = (1*10 + 5*10 + 2*10) / 30
        assert two_track_reader.summarize("track_a", "chr1", 0, 30, "mean") == pytest.approx(80.0 / 30.0)
        assert two_track_reader.summarize("track_b", "chr1", 0, 30, "mean") == pytest.approx(3.0)

    def test_sparse_mean_treats_uncovered_bases_as_zero(self, tmp_path: Path) -> None:
        sparse = _write_bigwig(tmp_path / "sparse.bw", [("chr1", 0, 10, 5.0)])
        reader = BigWigSignalReader({"sparse": str(sparse)})

        # Signal covers 10/100 bases, so the full-span mean is 5 * 10 / 100.
        assert reader.summarize("sparse", "chr1", 0, 100, "mean") == pytest.approx(0.5)

    def test_summarize_max(self, two_track_reader: BigWigSignalReader) -> None:
        assert two_track_reader.summarize("track_a", "chr1", 0, 30, "max") == pytest.approx(5.0)
        assert two_track_reader.summarize("track_b", "chr1", 0, 30, "max") == pytest.approx(3.0)

    def test_chrom_name_translation(self, two_track_reader: BigWigSignalReader) -> None:
        # bigWig stores "chr1"; a "1" query should still resolve.
        assert two_track_reader.summarize("track_a", "1", 10, 20, "max") == pytest.approx(5.0)

    def test_missing_chromosome_returns_none(self, two_track_reader: BigWigSignalReader) -> None:
        assert two_track_reader.summarize("track_a", "chrZ", 0, 10, "mean") is None

    def test_empty_interval_returns_none(self, two_track_reader: BigWigSignalReader) -> None:
        assert two_track_reader.summarize("track_a", "chr1", 20, 20, "mean") is None

    def test_partially_out_of_bounds_interval_returns_none(self, two_track_reader: BigWigSignalReader) -> None:
        assert two_track_reader.summarize("track_a", "chr1", 900, 1100, "mean") is None

    def test_mean_reuses_cached_chromosome_sizes(self, two_track_reader: BigWigSignalReader) -> None:
        handle = two_track_reader._handle("track_a")
        handle_spy = MagicMock(wraps=handle)
        two_track_reader._handles["track_a"] = handle_spy

        two_track_reader.summarize("track_a", "chr1", 0, 30, "mean")
        two_track_reader.summarize("track_a", "chr1", 0, 30, "mean")

        assert handle_spy.chroms.call_count == 1

    def test_invalid_summary_raises(self, two_track_reader: BigWigSignalReader) -> None:
        with pytest.raises(ValueError, match="Unsupported bigWig summary"):
            two_track_reader.summarize("track_a", "chr1", 0, 10, "median")

    def test_empty_tracks_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            BigWigSignalReader({})

    def test_missing_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="track_a"):
            BigWigSignalReader({"track_a": str(tmp_path / "does_not_exist.bw")})

    def test_close_clears_handles(self, two_track_reader: BigWigSignalReader) -> None:
        two_track_reader.summarize("track_a", "chr1", 0, 10, "mean")
        assert two_track_reader._handles
        two_track_reader.close()
        assert not two_track_reader._handles


class TestBigWigManifestLoading:
    def test_load_bigwig_reader(self, tmp_path: Path) -> None:
        a = _write_bigwig(tmp_path / "a.bw", [("chr1", 0, 30, 1.0)])
        manifest = tmp_path / "tracks.yaml"
        manifest.write_text(yaml.safe_dump({"tracks": {"Astrocyte": str(a)}}))
        reader = load_bigwig_reader(str(manifest))
        assert isinstance(reader, BigWigSignalReader)
        assert reader.track_names == ["Astrocyte"]

    def test_missing_manifest_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="manifest not found"):
            load_bigwig_reader(str(tmp_path / "nope.yaml"))

    def test_manifest_without_tracks_raises(self, tmp_path: Path) -> None:
        manifest = tmp_path / "bad.yaml"
        manifest.write_text(yaml.safe_dump({"not_tracks": {}}))
        with pytest.raises(ValueError, match="non-empty 'tracks' mapping"):
            load_bigwig_reader(str(manifest))

    def test_relative_track_path_resolves_from_manifest_directory(self, tmp_path: Path) -> None:
        manifest_dir = tmp_path / "manifests"
        tracks_dir = tmp_path / "tracks"
        manifest_dir.mkdir()
        tracks_dir.mkdir()
        track = _write_bigwig(tracks_dir / "a.bw", [("chr1", 0, 30, 1.0)])
        manifest = manifest_dir / "tracks.yaml"
        manifest.write_text(yaml.safe_dump({"tracks": {"Astrocyte": "../tracks/a.bw"}}))

        reader = load_bigwig_reader(manifest)

        assert reader.summarize("Astrocyte", "chr1", 0, 30, "mean") == pytest.approx(1.0)
        assert reader._paths["Astrocyte"] == str(track.resolve())


class TestBuildScoreSource:
    def test_bigwig_prefix(self, tmp_path: Path) -> None:
        a = _write_bigwig(tmp_path / "a.bw", [("chr1", 0, 30, 1.0)])
        manifest = tmp_path / "tracks.yaml"
        manifest.write_text(yaml.safe_dump({"tracks": {"Astrocyte": str(a)}}))
        source = build_score_source(f"bigwig:{manifest}")
        assert isinstance(source, BigWigScoreSource)
        assert not source.needs_sequence_input
        assert source.track_names(None) == ["Astrocyte"]

    def test_empty_bigwig_prefix_raises(self) -> None:
        with pytest.raises(ValueError, match="track manifest"):
            build_score_source("bigwig:")

    @patch("regrex.evaluation.score_source.load_model")
    def test_model_reference_falls_through_to_model_zoo(self, mock_load_model: MagicMock) -> None:
        model = MagicMock(spec=BaseModel)
        mock_load_model.return_value = model

        source = build_score_source("test-model", device="cpu")

        mock_load_model.assert_called_once_with("test-model", device="cpu", registry_path=None)
        assert isinstance(source, SequenceScoreSource)
        assert source.model is model
