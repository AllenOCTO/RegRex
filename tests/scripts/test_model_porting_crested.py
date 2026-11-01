"""Tests for the CRESTED -> RegRex porting script.

Covers the TensorFlow/crested-free logic: target-name loading, the architecture
porter registry, and dilated_cnn config derivation + weight transfer driven by a
lightweight duck-typed fake Keras model.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_SCRIPT = Path(__file__).parents[2] / "scripts" / "model_porting" / "crested.py"
_spec = importlib.util.spec_from_file_location("crested_porting", _SCRIPT)
porting = importlib.util.module_from_spec(_spec)
sys.modules["crested_porting"] = porting  # needed so @dataclass can resolve the module
_spec.loader.exec_module(porting)


class FakeLayer:
    """Minimal stand-in for a Keras layer exposing name/get_weights/get_config."""

    def __init__(self, name, weights=None, config=None, cls_name=None):
        self.name = name
        self._weights = weights or []
        self._config = config or {}
        if cls_name is not None:
            # Make type(layer).__name__ match Keras for this instance only.
            self.__class__ = type(cls_name, (FakeLayer,), {})

    def get_weights(self):
        return self._weights

    def get_config(self):
        return self._config


class FakeKerasModel:
    """Minimal stand-in exposing layers/input_shape/output_shape."""

    def __init__(self, layers, seq_len, num_classes):
        self.layers = layers
        self.input_shape = (None, seq_len, 4)
        self.output_shape = (None, num_classes)


def _make_fake_dilated_cnn(
    seq_len=64,
    fc_filters=8,
    fc_size=5,
    num_filters=8,
    filter_size=3,
    n_dil=2,
    num_classes=3,
    output_activation="softplus",
):
    rng = np.random.default_rng(0)
    bn_cfg = {"momentum": 0.1, "epsilon": 0.001}

    def bn_weights(n):
        return [rng.standard_normal(n).astype(np.float32) for _ in range(4)]

    layers = [
        FakeLayer(
            "conv1d",
            weights=[rng.standard_normal((fc_size, 4, fc_filters)).astype(np.float32)],
            cls_name="Conv1D",
        ),
        FakeLayer("batch_normalization", weights=bn_weights(fc_filters), config=bn_cfg, cls_name="BatchNormalization"),
        FakeLayer("dropout_0", config={"rate": 0.1}, cls_name="Dropout"),
    ]
    for i in range(1, n_dil + 1):
        in_ch = fc_filters if i == 1 else num_filters
        layers.append(
            FakeLayer(
                f"bpnet_{i}conv",
                weights=[rng.standard_normal((filter_size, in_ch, num_filters)).astype(np.float32)],
                cls_name="Conv1D",
            )
        )
        layers.append(
            FakeLayer(f"bpnet_{i}bn", weights=bn_weights(num_filters), config=bn_cfg, cls_name="BatchNormalization")
        )
    layers.append(
        FakeLayer(
            "dense_out",
            weights=[
                rng.standard_normal((num_filters, num_classes)).astype(np.float32),
                rng.standard_normal(num_classes).astype(np.float32),
            ],
            config={"use_bias": True, "activation": output_activation},
        )
    )
    return FakeKerasModel(layers, seq_len=seq_len, num_classes=num_classes)


def test_load_target_names(tmp_path):
    f = tmp_path / "targets.txt"
    f.write_text("# header comment\nA\n\nB\n  C  \n")
    assert porting.load_target_names(f) == ["A", "B", "C"]


def test_load_target_names_empty_raises(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("# only a comment\n\n")
    with pytest.raises(ValueError, match="No target names"):
        porting.load_target_names(f)


def test_get_porter_unknown_raises():
    with pytest.raises(ValueError, match="Unsupported architecture"):
        porting.get_porter("does_not_exist")


def test_dilated_cnn_registered():
    assert "dilated_cnn" in porting._ZOO_PORTERS


def test_infer_architecture_dilated_cnn():
    keras_model = _make_fake_dilated_cnn()
    assert porting.infer_architecture(keras_model) == "dilated_cnn"


def test_infer_architecture_no_match_raises():
    unknown = FakeKerasModel([FakeLayer("dense", config={})], seq_len=64, num_classes=3)
    with pytest.raises(ValueError, match="Could not infer a unique architecture"):
        porting.infer_architecture(unknown)


def test_derive_dilated_cnn_config():
    keras_model = _make_fake_dilated_cnn(seq_len=64, fc_filters=8, fc_size=5, num_filters=8, filter_size=3, n_dil=2)
    config = porting._derive_dilated_cnn_config(keras_model)

    assert config["input_length"] == 64
    assert config["first_conv_filters"] == 8
    assert config["first_conv_filter_size"] == 5
    assert config["n_dil_layers"] == 2
    assert config["num_filters"] == 8
    assert config["filter_size"] == 3
    assert config["first_conv_normalization"]["eps"] == pytest.approx(0.001)
    assert config["normalization"]["_target_"] == "torch.nn.BatchNorm1d"
    assert config["first_conv_dropout"]["p"] == pytest.approx(0.1)
    assert config["dense_bias"] is True
    assert config["output_activation"] == {"_target_": "torch.nn.Softplus"}


def test_output_activation_derived_from_dense_head():
    """The head activation is read from ``dense_out``, not hardcoded: softplus (DeepBICCN2)
    vs linear/None (DeepBICCN) are ported distinctly."""
    softplus_model = _make_fake_dilated_cnn(output_activation="softplus")
    assert porting._derive_dilated_cnn_config(softplus_model)["output_activation"] == {"_target_": "torch.nn.Softplus"}

    linear_model = _make_fake_dilated_cnn(output_activation="linear")
    assert porting._derive_dilated_cnn_config(linear_model)["output_activation"] is None


def test_unsupported_output_activation_raises():
    keras_model = _make_fake_dilated_cnn(output_activation="mish")
    with pytest.raises(ValueError, match="Unsupported dense_out activation"):
        porting._derive_dilated_cnn_config(keras_model)


def test_stem_detection_survives_name_suffixes():
    """CRESTED suffixes stem layer names (e.g. ``conv1d_3``) when several models share a
    Keras session; detection and config derivation must find the stem structurally."""
    keras_model = _make_fake_dilated_cnn(seq_len=64, fc_filters=8, fc_size=5)
    for layer in keras_model.layers:
        if layer.name == "conv1d":
            layer.name = "conv1d_3"
        elif layer.name == "batch_normalization":
            layer.name = "batch_normalization_3"

    assert porting.infer_architecture(keras_model) == "dilated_cnn"
    config = porting._derive_dilated_cnn_config(keras_model)
    assert config["first_conv_filters"] == 8
    assert config["first_conv_filter_size"] == 5


def test_derive_dilated_cnn_config_no_dilated_bn():
    keras_model = _make_fake_dilated_cnn(n_dil=2)
    keras_model.layers = [
        layer for layer in keras_model.layers if not layer.name.endswith("bn") or layer.name == "batch_normalization"
    ]
    config = porting._derive_dilated_cnn_config(keras_model)
    assert config["normalization"] is None


def test_port_dilated_cnn_transfers_weights():
    keras_model = _make_fake_dilated_cnn(seq_len=64, n_dil=2, num_classes=3)
    target_names = ["t0", "t1", "t2"]

    ported = porting._port_dilated_cnn(keras_model, target_names)
    layers = {layer.name: layer for layer in keras_model.layers}
    model = ported.model

    assert model.target_names == target_names

    # First conv kernel: keras [W, in, out] -> torch [out, in, W]
    expected = torch.tensor(layers["conv1d"].get_weights()[0]).permute(2, 1, 0)
    torch.testing.assert_close(model.first_conv.weight.data, expected)

    # First BN gamma
    torch.testing.assert_close(model.first_bn.weight.data, torch.tensor(layers["batch_normalization"].get_weights()[0]))

    # Dense head: keras [in, out] -> torch [out, in]
    torch.testing.assert_close(model.output_linear.weight.data, torch.tensor(layers["dense_out"].get_weights()[0]).T)
    torch.testing.assert_close(model.output_linear.bias.data, torch.tensor(layers["dense_out"].get_weights()[1]))


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.heavy("downloads the CRESTED DeepPBMC model; needs the optional crested and tensorflow packages")
def test_port_crested_deeppbmc_end_to_end():
    """Download a real CRESTED model, infer its architecture, port it, and check output parity.

    Requires the optional 'crested' dependency group and network access; skipped
    otherwise. ``crested.get_model`` returns the .keras path and the output class
    names, so the target names come straight from crested (no file needed).
    """
    crested = pytest.importorskip("crested")
    pytest.importorskip("tensorflow")

    model_path, output_names = crested.get_model("DeepPBMC")
    keras_model = porting.load_keras_model(Path(model_path))

    target_names = list(output_names)
    assert len(target_names) == int(keras_model.output_shape[-1])

    architecture = porting.infer_architecture(keras_model)
    ported = porting.get_porter(architecture)(keras_model, target_names)

    assert ported.model.target_names == target_names
    porting.verify_transfer(keras_model, ported)
    porting.validate(keras_model, ported, rel_tol=1e-2)
