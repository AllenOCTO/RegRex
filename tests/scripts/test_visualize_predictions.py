"""Tests for config-reading logic in scripts/visualize_predictions.py."""

import numpy as np
import pytest
from omegaconf import OmegaConf

from scripts import visualize_predictions


def _read_model_config(hparams: dict) -> tuple[int, int, int]:
    """Replicate the config-reading block from visualize_predictions.py."""
    model_bin_size = int(hparams.get("model_config", {}).get("bin_size", 128))
    model_output_bins = int(hparams.get("model_config", {}).get("output_bins", 896))
    seq_length = int(hparams.get("model_config", {}).get("input_length", 196608))
    return model_bin_size, model_output_bins, seq_length


class TestReadModelConfig:
    def test_defaults_when_model_config_absent(self):
        bin_size, output_bins, seq_length = _read_model_config({})
        assert bin_size == 128
        assert output_bins == 896
        assert seq_length == 196608

    def test_values_from_model_config(self):
        hparams = {"model_config": {"bin_size": 64, "output_bins": 448, "input_length": 98304}}
        bin_size, output_bins, seq_length = _read_model_config(hparams)
        assert bin_size == 64
        assert output_bins == 448
        assert seq_length == 98304

    def test_seq_length_not_hardcoded_to_enformer_default(self):
        """A checkpoint with a different input_length must not silently use 196608."""
        hparams = {"model_config": {"input_length": 131072}}
        _, _, seq_length = _read_model_config(hparams)
        assert seq_length == 131072
        assert seq_length != 196608

    def test_omegaconf_values_cast_to_int(self):
        """OmegaConf may return non-int scalars; ensure int() cast is applied."""
        raw = OmegaConf.create({"model_config": {"bin_size": 128, "output_bins": 896, "input_length": 196608}})
        hparams = OmegaConf.to_container(raw, resolve=True)
        bin_size, output_bins, seq_length = _read_model_config(hparams)
        assert isinstance(bin_size, int)
        assert isinstance(output_bins, int)
        assert isinstance(seq_length, int)

    def test_partial_model_config_uses_defaults_for_missing_keys(self):
        hparams = {"model_config": {"bin_size": 64}}
        bin_size, output_bins, seq_length = _read_model_config(hparams)
        assert bin_size == 64
        assert output_bins == 896  # default
        assert seq_length == 196608  # default


class TestGetTargets:
    def test_missing_track_fails_before_opening_any_bigwig(self, tmp_path, monkeypatch):
        """Missing expected tracks must not be represented as all-zero targets."""
        present_path = tmp_path / "B__cell__All_Coverage.bw"
        present_path.touch()

        def open_bigwig(_):
            pytest.fail("BigWig files must not be opened after preflight failure")

        monkeypatch.setattr(visualize_predictions.pyBigWig, "open", open_bigwig)

        with pytest.raises(FileNotFoundError) as exc_info:
            visualize_predictions.get_targets(str(tmp_path), ["B_cell", "CD8_T_cell"], "chr1", 0, 4, 2)

        assert "CD8_T_cell" in str(exc_info.value)
        assert str(tmp_path / "CD8__T__cell__All_Coverage.bw") in str(exc_info.value)

    def test_present_all_zero_tracks_are_returned_as_valid_data(self, tmp_path, monkeypatch):
        """A present BigWig containing zeros must remain distinguishable from a missing one."""
        paths = [
            tmp_path / "B__cell__All_Coverage.bw",
            tmp_path / "CD8__T__cell__All_Coverage.bw",
        ]
        for path in paths:
            path.touch()

        class FakeBigWig:
            def close(self):
                pass

        opened_paths = []

        def open_bigwig(path):
            opened_paths.append(path)
            return FakeBigWig()

        monkeypatch.setattr(visualize_predictions.pyBigWig, "open", open_bigwig)
        monkeypatch.setattr(
            visualize_predictions,
            "bigwig_bins_intervals",
            lambda **kwargs: np.zeros(kwargs["T"], dtype=np.float32),
        )

        targets = visualize_predictions.get_targets(str(tmp_path), ["B_cell", "CD8_T_cell"], "chr1", 0, 4, 2)

        np.testing.assert_array_equal(targets, np.zeros((2, 2), dtype=np.float32))
        assert opened_paths == [str(path) for path in paths]

    def test_missing_chromosome_fails_with_track_context(self, tmp_path, monkeypatch):
        """A present track without the requested chromosome must not become zeros."""
        path = tmp_path / "B__cell__All_Coverage.bw"
        path.touch()

        class FakeBigWig:
            def chroms(self):
                return {"chr2": 4}

            def close(self):
                pass

        monkeypatch.setattr(visualize_predictions.pyBigWig, "open", lambda _: FakeBigWig())

        with pytest.raises(ValueError) as exc_info:
            visualize_predictions.get_targets(str(tmp_path), ["B_cell"], "chr1", 0, 4, 2)

        message = str(exc_info.value)
        assert "B_cell" in message
        assert str(path) in message
        assert "chr1" in message
