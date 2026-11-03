"""Normalized composition of generation objective and edit losses."""

from dataclasses import dataclass
from math import isfinite

import torch

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


#: The composed-loss terms a run reports per iteration, in report order.
#: ``edit_fraction`` is the reported name of :attr:`LossContributions.cumulative_edit_fraction`;
#: the total is reported separately, so it is not one of these.
LOSS_DIAGNOSTIC_NAMES = (
    "edit_fraction",
    "normalized_output_loss",
    "normalized_input_loss",
    "weighted_output_contribution",
    "weighted_input_contribution",
)


@dataclass(frozen=True)
class LossContributions:
    """Terms produced by normalized generation-loss composition."""

    normalized_output_loss: torch.Tensor
    cumulative_edit_fraction: torch.Tensor
    normalized_input_loss: torch.Tensor
    weighted_output_contribution: torch.Tensor
    weighted_input_contribution: torch.Tensor
    total_loss: torch.Tensor


@dataclass(frozen=True)
class NormalizedLossComposition:
    """Blend dimensionless output loss with edit-budget utilization.

    Output objectives are responsible for their own stable, stage-frozen
    normalization. The input term is the cumulative edit fraction divided by
    ``edit_budget_fraction``. A separate constraint must enforce any hard cap.

    Args:
        output_weight: Relative output contribution in the closed interval
            ``[0, 1]``; input contribution uses ``1 - output_weight``.
        edit_budget_fraction: Positive fraction of all design positions used as
            the input normalization scale, in the interval ``(0, 1]``.
    """

    output_weight: float
    edit_budget_fraction: float

    def __post_init__(self) -> None:
        output_weight = _validate_finite_number("output_weight", self.output_weight)
        edit_budget_fraction = _validate_finite_number(
            "edit_budget_fraction",
            self.edit_budget_fraction,
        )
        if not 0.0 <= output_weight <= 1.0:
            msg = f"output_weight must be in [0, 1], got {self.output_weight!r}"
            logger.error(msg)
            raise ValueError(msg)
        if not 0.0 < edit_budget_fraction <= 1.0:
            msg = (
                "edit_budget_fraction must be in (0, 1]; use a separate hard cap "
                f"for a zero-edit constraint, got {self.edit_budget_fraction!r}"
            )
            logger.error(msg)
            raise ValueError(msg)
        object.__setattr__(self, "output_weight", output_weight)
        object.__setattr__(self, "edit_budget_fraction", edit_budget_fraction)

    def compose(
        self,
        normalized_output_loss: torch.Tensor,
        cumulative_edit_fraction: torch.Tensor,
    ) -> LossContributions:
        """Compose shape-matched losses while preserving their gradients.

        Args:
            normalized_output_loss: Dimensionless scalar or per-sequence loss.
            cumulative_edit_fraction: Shape-matched fraction of positions
                edited relative to the persistent input reference.

        Returns:
            Normalized, weighted, and total loss tensors with the input shapes.

        Raises:
            TypeError: If either loss is not a real floating-point tensor.
            ValueError: If tensor shapes or devices differ.
        """
        _validate_loss_tensor("normalized_output_loss", normalized_output_loss)
        _validate_loss_tensor("cumulative_edit_fraction", cumulative_edit_fraction)
        if normalized_output_loss.shape != cumulative_edit_fraction.shape:
            msg = (
                "normalized_output_loss and cumulative_edit_fraction must have "
                f"identical shapes, got {tuple(normalized_output_loss.shape)} and "
                f"{tuple(cumulative_edit_fraction.shape)}"
            )
            logger.error(msg)
            raise ValueError(msg)
        if normalized_output_loss.device != cumulative_edit_fraction.device:
            msg = (
                "normalized_output_loss and cumulative_edit_fraction must be on "
                f"the same device, got {normalized_output_loss.device} and "
                f"{cumulative_edit_fraction.device}"
            )
            logger.error(msg)
            raise ValueError(msg)

        normalized_input_loss = cumulative_edit_fraction / self.edit_budget_fraction
        weighted_output = self.output_weight * normalized_output_loss
        weighted_input = (1.0 - self.output_weight) * normalized_input_loss
        return LossContributions(
            normalized_output_loss=normalized_output_loss,
            cumulative_edit_fraction=cumulative_edit_fraction,
            normalized_input_loss=normalized_input_loss,
            weighted_output_contribution=weighted_output,
            weighted_input_contribution=weighted_input,
            total_loss=weighted_output + weighted_input,
        )


def _validate_finite_number(name: str, value: float) -> float:
    if isinstance(value, bool):
        msg = f"{name} must be a finite number, got {value!r}"
        logger.error(msg)
        raise ValueError(msg)
    try:
        validated = float(value)
    except (TypeError, ValueError) as error:
        msg = f"{name} must be a finite number, got {value!r}"
        logger.error(msg)
        raise ValueError(msg) from error
    if not isfinite(validated):
        msg = f"{name} must be a finite number, got {value!r}"
        logger.error(msg)
        raise ValueError(msg)
    return validated


def _validate_loss_tensor(name: str, value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor):
        msg = f"{name} must be a torch.Tensor, got {type(value).__name__}"
        logger.error(msg)
        raise TypeError(msg)
    if not torch.is_floating_point(value) or torch.is_complex(value):
        msg = f"{name} must be a real floating-point tensor, got {value.dtype}"
        logger.error(msg)
        raise TypeError(msg)
