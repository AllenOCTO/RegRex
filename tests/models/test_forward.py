"""Synthetic contracts for shared mask-aware model calls."""

import pytest
import torch

from regrex.models.base import BaseModel
from regrex.models.forward import forward_onehot_with_content_mask, forward_with_content_mask
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot


class _SpeciesModel(BaseModel):
    input_length = 3
    bin_size = 1
    output_bins = 1
    target_names = {"human": ["track"], "mouse": ["track"]}

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(1, NUM_BASES + 1, dtype=torch.float32))
        self.received_species = None

    def forward(self, x):
        onehot = indices_to_onehot(x)
        return {species: self.forward_onehot(onehot, species=species) for species in self.target_names}

    def forward_onehot(self, x, species=None):
        self.received_species = species
        scale = {None: 1, "human": 1, "mouse": 2}[species]
        return (x * self.weight).sum(dim=(1, 2))[:, None, None] * scale


class _MaskedSpeciesModel(_SpeciesModel):
    consumes_content_mask = True

    def __init__(self):
        super().__init__()
        self.received_mask = "unset"

    def forward(self, x, *, content_mask=None):
        onehot = indices_to_onehot(x)
        return {
            species: self.forward_onehot(onehot, species=species, content_mask=content_mask)
            for species in self.target_names
        }

    def forward_onehot(self, x, species=None, *, content_mask=None):
        self.received_mask = content_mask
        if content_mask is not None:
            x = x * content_mask.unsqueeze(-1)
        return super().forward_onehot(x, species=species)


@pytest.mark.parametrize("model_type", [_SpeciesModel, _MaskedSpeciesModel])
@pytest.mark.parametrize("species", [None, "human", "mouse"])
@pytest.mark.parametrize("masked", [False, True])
def test_onehot_outputs_and_gradients(model_type, species, masked):
    model = model_type()
    x = indices_to_onehot(torch.tensor([[0, 1, 2]])).requires_grad_()
    mask = torch.tensor([[True, False, True]]) if masked else None

    output = forward_onehot_with_content_mask(model, x, species=species, content_mask=mask)

    active = mask if masked and model.consumes_content_mask else torch.ones(x.shape[:2], dtype=torch.bool)
    scale = 2 if species == "mouse" else 1
    expected = (x * model.weight * active.unsqueeze(-1)).sum(dim=(1, 2))[:, None, None] * scale
    torch.testing.assert_close(output, expected)
    assert output.shape == (1, model.output_bins, 1)
    assert model.received_species == species
    if model.consumes_content_mask:
        assert model.received_mask is mask

    input_grad, weight_grad = torch.autograd.grad(output.sum(), (x, model.weight))
    torch.testing.assert_close(input_grad, model.weight.expand_as(x) * active.unsqueeze(-1) * scale)
    torch.testing.assert_close(weight_grad, (x * active.unsqueeze(-1)).sum(dim=(0, 1)) * scale)


@pytest.mark.parametrize("model_type", [_SpeciesModel, _MaskedSpeciesModel])
def test_integer_species_mapping_and_hooks(model_type):
    model = model_type()
    seq = torch.tensor([[0, 1, 2]])
    mask = torch.tensor([[True, False, True]])
    calls = []

    def pre_hook(module, args, kwargs):
        calls.append("pre")
        assert args[0] is seq
        if model.consumes_content_mask:
            assert kwargs["content_mask"] is mask
        else:
            assert kwargs == {}

    def post_hook(module, args, output):
        calls.append("post")
        # The adapter must preserve even a hook-replaced output mapping.
        return {key: value * 3 for key, value in output.items()}

    model.register_forward_pre_hook(pre_hook, with_kwargs=True)
    model.register_forward_hook(post_hook)
    output = forward_with_content_mask(model, seq, content_mask=mask)

    assert calls == ["pre", "post"]
    assert isinstance(output, dict)
    assert set(output) == {"human", "mouse"}
    expected = 12.0 if model.consumes_content_mask else 18.0
    torch.testing.assert_close(output["human"], torch.tensor([[[expected]]]))
    torch.testing.assert_close(output["mouse"], output["human"] * 2)
    output["mouse"].sum().backward()
    expected_grad = torch.tensor([6.0, 0.0 if model.consumes_content_mask else 6.0, 6.0, 0.0])
    torch.testing.assert_close(model.weight.grad, expected_grad)


@pytest.mark.parametrize("consumes", [False, True])
@pytest.mark.parametrize("onehot", [False, True])
def test_model_exceptions_propagate_without_retry(consumes, onehot):
    error = TypeError("model computation failed")

    class BrokenModel(_SpeciesModel):
        consumes_content_mask = consumes

        def forward(self, x, **kwargs):
            return self.forward_onehot(x, **kwargs)

        def forward_onehot(self, x, **kwargs):
            self.calls += 1
            raise error

    model = BrokenModel()
    model.calls = 0
    seq = torch.tensor([[0, 1, 2]])
    with pytest.raises(TypeError) as caught:
        if onehot:
            forward_onehot_with_content_mask(model, indices_to_onehot(seq), content_mask=torch.ones_like(seq).bool())
        else:
            forward_with_content_mask(model, seq, content_mask=torch.ones_like(seq).bool())
    assert caught.value is error
    assert model.calls == 1


def test_onehot_preserves_output_identity_and_bypasses_integer_hooks():
    model = _SpeciesModel()
    output = torch.ones(1, 1, 1, requires_grad=True)
    model.forward_onehot = lambda x, species=None: output
    calls = []
    model.register_forward_hook(lambda *args: calls.append("integer hook"))

    assert forward_onehot_with_content_mask(model, torch.zeros(1, 3, NUM_BASES)) is output
    assert calls == []


@pytest.mark.parametrize("onehot", [False, True])
def test_declared_capability_requires_mask_signature(onehot):
    # A false capability declaration must fail, not silently retry without the mask.
    class InvalidCapabilityModel(_SpeciesModel):
        consumes_content_mask = True

    model = InvalidCapabilityModel()
    seq = torch.tensor([[0, 1, 2]])
    with pytest.raises(TypeError, match="content_mask"):
        if onehot:
            forward_onehot_with_content_mask(model, indices_to_onehot(seq))
        else:
            forward_with_content_mask(model, seq)
