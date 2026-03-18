"""Layer embedding extraction for sequence-to-function models.

Uses PyTorch forward hooks to capture activations from any named module
inside a :class:`~enhancerdesigner.models.base.BaseModel`.
"""

from __future__ import annotations

import torch

from enhancerdesigner.interpretation._utils import prepare_onehot
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def list_layers(model: BaseModel) -> list[str]:
    """Return the names of all submodules that can be hooked.

    Parameters
    ----------
    model
        Any model implementing :class:`BaseModel`.

    Returns
    -------
    Sorted list of fully-qualified module names (e.g.
    ``"model.transformer"``).
    """
    return sorted(name for name, _ in model.named_modules() if name)


def extract_layer_embeddings(
    model: BaseModel,
    x: torch.Tensor,
    layer_name: str,
    species: str | None = None,
    batch_size: int = 8,
) -> torch.Tensor:
    """Extract activations from a named layer for all input sequences.

    Parameters
    ----------
    model
        Any model implementing :class:`BaseModel`.
    x
        Integer-encoded sequences ``(B, L)``.
    layer_name
        Fully-qualified name of the submodule to hook (as returned by
        :func:`list_layers`).
    species
        Species head for multi-species models.
    batch_size
        Number of sequences per forward pass.

    Returns
    -------
    Concatenated activations from the requested layer, shape
    ``(B, ...)`` where the trailing dimensions depend on the layer.

    Raises
    ------
    ValueError
        If ``layer_name`` is not found in the model.
    """
    # Validate layer name
    module_dict = dict(model.named_modules())
    if layer_name not in module_dict:
        available = list_layers(model)
        raise ValueError(f"Layer {layer_name!r} not found in model. Available layers (last 10): {available[-10:]}")

    target_module = module_dict[layer_name]

    x_onehot = prepare_onehot(x, model).detach()  # (B, input_length, 4)
    B = x_onehot.shape[0]

    model.eval()
    results: list[torch.Tensor] = []
    captured: list[torch.Tensor] = []

    def _hook_fn(module: torch.nn.Module, input: tuple, output: torch.Tensor | tuple | list) -> None:  # noqa: ARG001, A002
        # Many modules (e.g. transformer blocks) return tuples of
        # (hidden_states, attention_weights, ...).  We extract the first
        # tensor element when the output is a tuple/list.
        if isinstance(output, (tuple, list)):
            output = output[0]
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                f"Hook on {layer_name!r} captured a non-tensor output of "
                f"type {type(output).__name__}. Only tensor or tuple/list "
                "outputs are supported."
            )
        captured.append(output.detach())

    for start in range(0, B, batch_size):
        end = min(start + batch_size, B)
        batch = x_onehot[start:end]

        captured.clear()
        handle = target_module.register_forward_hook(_hook_fn)
        try:
            with torch.no_grad():
                model.forward_onehot(batch, species=species)
        finally:
            handle.remove()

        if not captured:
            raise RuntimeError(
                f"Hook on {layer_name!r} was not triggered. The layer may not be on the forward path for this input."
            )
        if len(captured) > 1:
            logger.warning(
                f"Hook on {layer_name!r} fired {len(captured)} times in a "
                "single forward pass (module may be reused). Using the "
                "last captured activation."
            )
        results.append(captured[-1])

    return torch.cat(results, dim=0)
