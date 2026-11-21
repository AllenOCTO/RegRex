"""Opt-in reference initialisation of a new Borzoi (``model.weight_init=reference``).

Keras ``lecun_normal``/``he_normal`` draw from a normal truncated at two standard deviations and
rescaled by 1/0.87962566 so the drawn std is ``sqrt(scale / fan_in)`` (scale 1 or 2). The attention
follows the TensorFlow ``MultiheadAttention`` (calico/basenji ``06ce5d387e``): output projection
zero, relative-position biases ``he_normal`` with Keras' fan-in (``heads``) for ``(1, heads, 1, key)``.
"""

import math

import pytest
import torch
import torch.nn as nn
from borzoi_pytorch.pytorch_borzoi_transformer import Attention

from regrex.models import borzoi as borzoi_module
from regrex.models.borzoi import BorzoiWrapper, create_borzoi
from tests.models.test_borzoi_pretrained_loading import _human_only, _load, _write_targets

SMALL = {"input_length": 8192, "bin_size": 32, "output_bins": 7, "dim": 64, "depth": 2, "heads": 2}
TARGETS = [f"track_{i}" for i in range(300)]
TRUNCATED_STD = 0.87962566103423978  # Keras' literal: scipy.stats.truncnorm.std(-2, 2)


def test_truncation_factor_is_the_std_of_a_unit_normal_truncated_at_two():
    assert borzoi_module._KERAS_TRUNCATED_NORMAL_STD == pytest.approx(TRUNCATED_STD, abs=1e-15)
    draws = torch.nn.init.trunc_normal_(
        torch.empty(2_000_000, dtype=torch.float64), a=-2.0, b=2.0, generator=torch.Generator().manual_seed(0)
    )
    assert draws.std().item() == pytest.approx(TRUNCATED_STD, rel=2e-3)


def _build(weight_init: str, seed: int = 0) -> BorzoiWrapper:
    torch.manual_seed(seed)
    return create_borzoi(TARGETS, weight_init=weight_init, **SMALL)


def _layers(wrapper: BorzoiWrapper) -> dict[str, tuple[nn.Module, float]]:
    """Every Conv1d/Linear but the attention output projections, with its Keras scale: 2 in the tower, else 1."""
    tower = {id(m) for m in wrapper.model.transformer.modules()}
    return {
        name: (module, 2.0 if id(module) in tower else 1.0)
        for name, module in wrapper.model.named_modules()
        if isinstance(module, (nn.Conv1d, nn.Linear)) and not name.endswith(".to_out")
    }


def test_reference_init_matches_the_target_std_per_layer_class():
    wrapper = _build("reference")
    layers = _layers(wrapper)
    assert {scale for _, scale in layers.values()} == {1.0, 2.0}
    assert any(name.startswith("_heads.") for name in layers)  # heads are initialised too
    checked = {1.0: 0, 2.0: 0}
    for name, (module, scale) in layers.items():
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
        target = math.sqrt(scale / fan_in)
        weight = module.weight.detach().double()
        assert weight.abs().max() <= 2 * target / TRUNCATED_STD + 1e-6, name  # truncated at two raw stds
        if weight.numel() >= 4096:
            assert weight.std().item() == pytest.approx(target, rel=0.05), name
            checked[scale] += 1
        if module.bias is not None:
            assert torch.count_nonzero(module.bias) == 0, name
    assert checked[1.0] > 0 and checked[2.0] > 0


def test_attention_follows_the_tensorflow_multihead_attention():
    wrapper = _build("reference")
    attentions = [m for m in wrapper.model.transformer.modules() if isinstance(m, Attention)]
    assert len(attentions) == SMALL["depth"]
    target = math.sqrt(2.0 / SMALL["heads"])  # Keras fan-in of (1, heads, 1, key) is heads
    pooled = []
    for attention in attentions:
        assert torch.count_nonzero(attention.to_out.weight) == 0  # zero_initialize=True
        assert torch.count_nonzero(attention.to_out.bias) == 0
        for bias in (attention.rel_content_bias, attention.rel_pos_bias):
            assert bias.shape == (1, SMALL["heads"], 1, bias.shape[-1])
            assert bias.detach().abs().max() <= 2 * target / TRUNCATED_STD + 1e-6
            pooled.append(bias.detach().double().flatten())
    assert torch.cat(pooled).std().item() == pytest.approx(target, rel=0.1)
    # borzoi-pytorch also zeroes the output projection; the reference initialisation must keep that zero.
    default = _build("pytorch")
    for attention in (m for m in default.model.transformer.modules() if isinstance(m, Attention)):
        assert torch.count_nonzero(attention.to_out.weight) == 0


def test_reference_init_differs_from_the_default_and_is_seeded():
    default, reference = _build("pytorch"), _build("reference")
    again = _build("reference")
    head = "_heads.head.weight"
    assert not torch.equal(default.model.state_dict()[head], reference.model.state_dict()[head])
    for key, value in reference.model.state_dict().items():
        assert torch.equal(value, again.model.state_dict()[key]), key


def test_default_keeps_pytorch_initialisation(monkeypatch):
    """weight_init=pytorch never calls the reference initialiser; the model is the plain constructor's."""
    monkeypatch.setattr(borzoi_module, "initialize_reference_weights", _forbidden)
    built = _build("pytorch")
    torch.manual_seed(0)
    plain = BorzoiWrapper(output_heads={"head": len(TARGETS)}, **SMALL)
    for key, value in built.model.state_dict().items():
        assert torch.equal(value, plain.model.state_dict()[key]), key


def test_pretrained_loading_is_not_reinitialised(tmp_path, monkeypatch):
    monkeypatch.setattr(borzoi_module, "initialize_reference_weights", _forbidden)
    path, state = _human_only(tmp_path)
    wrapper = _load(path, _write_targets(tmp_path / "targets", {"human": 3}))
    live = wrapper.model.state_dict()
    for key, saved in state.items():
        assert torch.equal(live[key], saved), key


def test_unknown_weight_init_is_rejected():
    with pytest.raises(ValueError, match="weight_init must be"):
        create_borzoi(TARGETS, weight_init="xavier", **SMALL)


def _forbidden(model) -> None:
    raise AssertionError("reference initialisation must not run here")
