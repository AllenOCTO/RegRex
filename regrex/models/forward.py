"""Typed mask-aware forward entry points shared by model consumers."""

from typing import Protocol, cast

import torch

from regrex.models.base import BaseModel


class _IntegerForward(Protocol):
    def __call__(self, x: torch.Tensor, /) -> torch.Tensor | dict[str, torch.Tensor]: ...


class _MaskedIntegerForward(Protocol):
    def __call__(
        self, x: torch.Tensor, /, *, content_mask: torch.Tensor | None
    ) -> torch.Tensor | dict[str, torch.Tensor]: ...


class _MaskedOnehotForward(Protocol):
    def forward_onehot(
        self, x: torch.Tensor, *, species: str | None, content_mask: torch.Tensor | None
    ) -> torch.Tensor: ...


def forward_with_content_mask(
    model: torch.nn.Module,
    x: torch.Tensor,
    *,
    content_mask: torch.Tensor | None = None,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Call an integer-input model, forwarding masks only for declared capability.

    Args:
        model: A module, optionally declaring ``consumes_content_mask = True``.
        x: Integer sequence input ``(B, L)``.
        content_mask: Boolean ``(B, L)`` mask; True marks biological content.
            Passed unchanged, including None, to consuming models only.

    Returns:
        The original predictions ``(B, output_bins, C)`` or species-keyed dict.

    Calling the module (not its forward method) preserves PyTorch hooks. The
    capability declaration is trusted; signature errors and model exceptions
    propagate without retries. Mask validation belongs to the producer/model.
    """
    if getattr(model, "consumes_content_mask", False):
        return cast(_MaskedIntegerForward, model)(x, content_mask=content_mask)
    return cast(_IntegerForward, model)(x)


def forward_onehot_with_content_mask(
    model: BaseModel,
    x: torch.Tensor,
    *,
    species: str | None = None,
    content_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Call the differentiable one-hot path with model-owned mask dispatch.

    Args:
        model: Model whose capability declaration governs mask forwarding.
        x: Channels-last one-hot input ``(B, L, 4)``; passed without conversion
            or detaching so input and parameter gradients remain intact.
        species: Species head selection, passed unchanged to the model.
        content_mask: Boolean ``(B, L)`` mask; True marks biological content.
            Passed unchanged, including None, to consuming models only.

    Returns:
        The original predictions ``(B, output_bins, C)`` for the selected species.

    As with a direct forward_onehot call, module __call__ hooks are not invoked.
    Model exceptions propagate without fallback or signature probing.
    """
    if model.consumes_content_mask:
        return cast(_MaskedOnehotForward, model).forward_onehot(x, species=species, content_mask=content_mask)
    return model.forward_onehot(x, species=species)
