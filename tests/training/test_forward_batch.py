"""Small plain-module integration tests for mask-aware batch forwarding."""

import pytest
import torch

from regrex.models.forward import forward_with_content_mask
from regrex.training.batch_utils import forward_batch


@pytest.mark.parametrize("capability", [None, False, True])
@pytest.mark.parametrize("species_outputs", [False, True])
def test_plain_module_outputs_gradients_and_hooks(capability, species_outputs):
    class PlainModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self, x, **kwargs):
            assert x is seq
            if capability:
                assert kwargs["content_mask"] is mask
                x = x * kwargs["content_mask"]
            else:
                assert kwargs == {}
            result = x.sum(dim=1)[:, None, None] * self.weight
            self.result = {"human": result, "mouse": result * 2} if species_outputs else result
            return self.result

    model = PlainModel()
    if capability is not None:
        model.consumes_content_mask = capability
    seq = torch.tensor([[0, 1, 2]])
    mask = torch.tensor([[True, False, True]])
    calls = []
    model.register_forward_pre_hook(lambda *args: calls.append("pre"))
    model.register_forward_hook(lambda *args: calls.append("post"))

    direct = forward_with_content_mask(model, seq, content_mask=mask)
    assert direct is model.result
    output, resolved = forward_batch({"seq": seq, "content_mask": mask}, model, torch.device("cpu"))

    assert output is model.result
    assert resolved is mask
    assert calls == ["pre", "post", "pre", "post"]
    torch.testing.assert_close(output, direct)
    value = output["human"] if species_outputs else output
    torch.testing.assert_close(value, torch.tensor([[[4.0 if capability else 6.0]]]))
    value.sum().backward()
    torch.testing.assert_close(model.weight.grad, torch.tensor(2.0 if capability else 3.0))


def test_plain_module_without_mask_parameter():
    class SequenceOnly(torch.nn.Module):
        def forward(self, x):
            return x.unsqueeze(-1).float()

    seq = torch.tensor([[0, 1, 2]])
    output, mask = forward_batch(
        {"seq": seq, "content_mask": torch.ones_like(seq, dtype=torch.bool)}, SequenceOnly(), torch.device("cpu")
    )
    torch.testing.assert_close(output, seq.unsqueeze(-1).float())
    assert mask.all()


def test_integer_adapter_passes_default_none_to_consuming_module():
    class MaskRequired(torch.nn.Module):
        consumes_content_mask = True

        def forward(self, x, *, content_mask):
            assert content_mask is None
            return x

    seq = torch.tensor([[0, 1, 2]])
    assert forward_with_content_mask(MaskRequired(), seq) is seq
