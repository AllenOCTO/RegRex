"""Tests for normalized generation-loss composition."""

import pytest
import torch

from regrex.generating.loss_composition import NormalizedLossComposition


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("output_weight", -0.1),
        ("output_weight", 1.1),
        ("output_weight", float("nan")),
        ("edit_budget_fraction", 0.0),
        ("edit_budget_fraction", -0.1),
        ("edit_budget_fraction", 1.1),
        ("edit_budget_fraction", float("inf")),
        ("edit_budget_fraction", None),
    ],
)
def test_rejects_invalid_configuration(field: str, value: float | None) -> None:
    config: dict[str, object] = {"output_weight": 0.5, "edit_budget_fraction": 0.1}
    config[field] = value

    with pytest.raises(ValueError, match=field):
        NormalizedLossComposition(**config)  # type: ignore[arg-type]


@pytest.mark.parametrize("output_weight", [0.0, 0.5, 1.0])
def test_composes_normalized_terms(output_weight: float) -> None:
    composition = NormalizedLossComposition(output_weight, edit_budget_fraction=0.1)

    result = composition.compose(torch.tensor(2.0), torch.tensor(0.05))

    expected = output_weight * 2.0 + (1.0 - output_weight) * 0.5
    torch.testing.assert_close(result.normalized_input_loss, torch.tensor(0.5))
    torch.testing.assert_close(result.total_loss, torch.tensor(expected))


def test_supports_per_sequence_losses_without_broadcasting() -> None:
    composition = NormalizedLossComposition(0.25, edit_budget_fraction=0.2)
    output = torch.tensor([1.0, 2.0])
    edit_fraction = torch.tensor([0.1, 0.4])

    result = composition.compose(output, edit_fraction)

    torch.testing.assert_close(result.normalized_input_loss, torch.tensor([0.5, 2.0]))
    torch.testing.assert_close(result.total_loss, torch.tensor([0.625, 2.0]))


def test_rejects_shape_broadcasting() -> None:
    composition = NormalizedLossComposition(0.5, edit_budget_fraction=0.1)

    with pytest.raises(ValueError, match="identical shapes"):
        composition.compose(torch.tensor(1.0), torch.tensor([0.1, 0.2]))


def test_preserves_output_and_input_gradients() -> None:
    composition = NormalizedLossComposition(0.75, edit_budget_fraction=0.1)
    output = torch.tensor(2.0, requires_grad=True)
    edit_fraction = torch.tensor(0.05, requires_grad=True)

    composition.compose(output, edit_fraction).total_loss.backward()

    torch.testing.assert_close(output.grad, torch.tensor(0.75))
    torch.testing.assert_close(edit_fraction.grad, torch.tensor(2.5))


def test_budget_excess_remains_visible_for_independent_hard_cap() -> None:
    composition = NormalizedLossComposition(0.5, edit_budget_fraction=0.1)

    result = composition.compose(torch.tensor(0.0), torch.tensor(0.15))

    torch.testing.assert_close(result.normalized_input_loss, torch.tensor(1.5))
    torch.testing.assert_close(result.total_loss, torch.tensor(0.75))


@pytest.mark.parametrize("dtype", [torch.int64, torch.complex64])
def test_rejects_non_real_loss_tensors(dtype: torch.dtype) -> None:
    composition = NormalizedLossComposition(0.5, edit_budget_fraction=0.1)

    with pytest.raises(TypeError, match="real floating-point"):
        composition.compose(torch.ones((), dtype=dtype), torch.tensor(0.1))
