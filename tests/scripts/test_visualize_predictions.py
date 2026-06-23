"""Tests for config-reading logic in scripts/visualize_predictions.py."""

from omegaconf import OmegaConf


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
