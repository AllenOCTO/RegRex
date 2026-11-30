"""Shared kernel selection, precision, and adapter/cut-point invariants."""

from collections.abc import Mapping

import pytest
import torch
from torch import nn

from regrex.losses.regularization import KernelL2
from regrex.models.base import CutPoint, KernelGroup
from regrex.models.head_builder import AttachedHeadModel
from tests.api.test_model import TinyEncoderModel


class DeclaredEncoder(TinyEncoderModel):
    selections = {"kernels": (KernelGroup(("encoder",)),)}
    cut_points = {
        "encoder": CutPoint(bin_size=8, channels=4, regularization_groups=selections),
    }

    @property
    def regularization_groups(self) -> Mapping[str, tuple[KernelGroup, ...]]:
        return self.selections


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), True, "0.1", None])
def test_invalid_coefficients_fail_before_model_construction(value: object) -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        KernelL2({"l2": {"kernels": value}})


@pytest.mark.parametrize("config", [{"other": {}}, {"l2": []}])
def test_invalid_configuration_shape_is_rejected(config: dict) -> None:
    with pytest.raises(ValueError, match="regularization"):
        KernelL2(config)


def test_unsupported_enabled_group_is_not_silently_ignored() -> None:
    model = TinyEncoderModel(["a"])
    torch.testing.assert_close(KernelL2({"l2": {"kernels": 0.0}})(model), torch.tensor(0.0))
    with pytest.raises(ValueError, match="does not declare L2 groups"):
        KernelL2({"l2": {"kernels": 0.1}}).validate(model)


def test_aliases_are_counted_once_and_conflicting_ownership_fails() -> None:
    model = DeclaredEncoder(["a"])
    model.alias = model.encoder
    model.selections = {"kernels": (KernelGroup(("encoder", "alias")),)}
    term = KernelL2({"l2": {"kernels": 0.2}})
    expected = 0.2 * model.encoder.weight.square().sum()
    torch.testing.assert_close(term(model), expected)
    model.selections = {
        "kernels": (KernelGroup(("encoder",)),),
        "transformer": (KernelGroup(("alias",)),),
    }
    with pytest.raises(ValueError, match="conflicting groups or heads"):
        term.validate(model)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_kernel_reduction_preserves_gradients_without_reduced_precision_overflow(dtype: torch.dtype) -> None:
    model = DeclaredEncoder(["a"]).to(dtype=dtype)
    with torch.no_grad():
        model.encoder.weight.fill_(100)
    penalty = KernelL2({"l2": {"kernels": 1e-4}})(model)
    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    torch.testing.assert_close(penalty, torch.tensor(128.0, dtype=expected_dtype))
    penalty.backward()
    torch.testing.assert_close(model.encoder.weight.grad, torch.full_like(model.encoder.weight, 0.02))
    assert model.encoder.bias.grad is None
    assert model.head.weight.grad is None


def test_cut_point_selects_executed_backbone_and_readout_including_frozen_kernels() -> None:
    backbone = DeclaredEncoder(["a"])
    readout = nn.Linear(4, 1)
    model = AttachedHeadModel(backbone, readout, attach="encoder", input_length=64, num_tracks=1)
    with torch.no_grad():
        backbone.encoder.weight.fill_(1)
        backbone.head.weight.fill_(100)
        readout.weight.fill_(2)
    backbone.encoder.requires_grad_(False)
    penalty = KernelL2({"l2": {"kernels": 0.25}})(model)
    torch.testing.assert_close(penalty, torch.tensor(36.0))
    penalty.backward()
    torch.testing.assert_close(readout.weight.grad, torch.ones_like(readout.weight))
    assert backbone.encoder.weight.grad is None
    assert backbone.head.weight.grad is None
    assert readout.bias.grad is None


def test_cut_without_verified_groups_rejects_enabled_l2() -> None:
    model = AttachedHeadModel(TinyEncoderModel(["a"]), nn.Linear(4, 1), attach="encoder", input_length=64, num_tracks=1)
    with pytest.raises(ValueError, match="does not declare L2 groups"):
        KernelL2({"l2": {"kernels": 0.1}}).validate(model)


def test_selection_configuration_adds_no_checkpoint_tensors() -> None:
    model = DeclaredEncoder(["a"])
    before = {name: value.clone() for name, value in model.state_dict().items()}
    term = KernelL2({"l2": {"kernels": 0.2}})
    term.validate(model)
    term(model).backward()
    assert model.state_dict().keys() == before.keys()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])
