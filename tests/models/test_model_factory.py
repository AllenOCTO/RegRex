"""Shared model-config construction: nested sub-module configs reach the factory intact."""

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from regrex.models.dilated_cnn import DilatedCNN
from regrex.models.model_factory import build_model_from_config

CONF = Path(__file__).resolve().parents[2] / "conf"
_INPUT_LENGTH = 256


def _tiny_dilated_cnn_config() -> dict:
    """The packaged DilatedCNN config at a small width, keeping its nested sub-module configs."""
    config = OmegaConf.to_container(OmegaConf.load(CONF / "model" / "dilated_cnn.yaml"))
    assert isinstance(config, dict)
    assert config["first_conv_normalization"]["_target_"] == "torch.nn.BatchNorm1d", (
        "this regression needs a sub-module config the factory has to complete"
    )
    config.update(
        input_length=_INPUT_LENGTH,
        output_bins=1,
        first_conv_filters=8,
        first_conv_filter_size=5,
        n_dil_layers=1,
        num_filters=8,
    )
    return config


def test_builds_a_config_whose_submodules_need_factory_arguments():
    """``BatchNorm1d`` has no ``num_features`` in the config; only the factory can supply it."""
    model = build_model_from_config(_tiny_dilated_cnn_config(), target_names=["cellA", "cellB"])

    assert isinstance(model, DilatedCNN)
    assert model.target_names == ["cellA", "cellB"]
    assert model.input_length == _INPUT_LENGTH


def test_eager_recursive_instantiation_is_what_the_builder_avoids():
    """The plain Hydra default fails on the same config, which is why one builder owns the call."""
    import hydra

    with pytest.raises(Exception, match="num_features|BatchNorm1d"):
        hydra.utils.instantiate(OmegaConf.create(_tiny_dilated_cnn_config()), target_names=["cellA"])


def test_built_model_runs_a_forward_pass():
    model = build_model_from_config(_tiny_dilated_cnn_config(), target_names=["cellA", "cellB"]).eval()

    with torch.no_grad():
        out = model(torch.zeros(2, _INPUT_LENGTH, dtype=torch.long))

    assert out.shape == (2, 1, 2)
