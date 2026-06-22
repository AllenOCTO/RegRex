"""Tests for CrestedDilatedCNN (PyTorch port of crested.tl.zoo.dilated_cnn)."""

import pytest
import torch

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.models.crested import (
    CrestedDilatedCNN,
    _activation,
    create_crested_dilated_cnn,
)


def _kwargs(**overrides) -> dict:
    defaults = {
        "seq_len": 512,
        "num_classes": 3,
        "target_names": ["a", "b", "c"],
        "first_conv_filters": 16,
        "n_dil_layers": 3,
        "num_filters": 16,
    }
    defaults.update(overrides)
    return defaults


@pytest.fixture
def model() -> CrestedDilatedCNN:
    return CrestedDilatedCNN(**_kwargs())


def test_is_base_model(model):
    assert isinstance(model, BaseModel)


def test_base_model_properties(model):
    assert model.input_length == 512
    assert model.bin_size == 1
    assert model.output_bins == 1
    assert model.num_tracks == 3
    assert model.target_names == ["a", "b", "c"]


def test_forward_output_shape(model):
    x = torch.randint(0, 4, (2, 512))
    out = model(x)
    assert out.shape == (2, 1, 3)


def test_forward_onehot_shape_and_gradient(model):
    x = torch.rand(2, 512, 4, requires_grad=True)
    out = model.forward_onehot(x)
    assert out.shape == (2, 1, 3)
    out.sum().backward()
    assert x.grad is not None  # design path must preserve gradients


def test_forward_paths_agree(model):
    """Integer and one-hot paths produce the same result in eval mode."""
    model.eval()
    idx = torch.randint(0, 4, (2, 512))
    onehot = torch.nn.functional.one_hot(idx, num_classes=4).float()
    with torch.no_grad():
        torch.testing.assert_close(model(idx), model.forward_onehot(onehot))


def test_softplus_output_is_nonnegative(model):
    model.eval()
    with torch.no_grad():
        out = model(torch.randint(0, 4, (4, 512)))
    assert (out >= 0).all()


def test_batch_norm_toggle():
    assert CrestedDilatedCNN(**_kwargs(batch_norm=True)).first_bn is not None
    assert CrestedDilatedCNN(**_kwargs(batch_norm=False)).first_bn is None


def test_pooling_disabled_by_default(model):
    assert model.first_pool is None


def test_activation_none_in_dilated_layers():
    m = CrestedDilatedCNN(**_kwargs(activation="none"))
    assert all("activation" not in layer for layer in m.dil_layers)


def test_factory_infers_num_classes():
    m = create_crested_dilated_cnn(target_names=["x", "y"], seq_len=256, first_conv_filters=8, num_filters=8)
    assert m.num_tracks == 2


def test_factory_rejects_multispecies():
    with pytest.raises(NotImplementedError):
        create_crested_dilated_cnn(target_names={"mouse": ["x"]})


def test_target_names_length_mismatch_raises():
    with pytest.raises(ValueError, match="num_classes"):
        CrestedDilatedCNN(**_kwargs(target_names=["a", "b"]))


def test_unknown_activation_raises():
    with pytest.raises(ValueError, match="Unrecognized activation"):
        _activation("not_an_activation")


def test_freezing_structure_keys(model):
    assert set(model.freezing_structure) == {"backbone", "conv_blocks", "head"}
