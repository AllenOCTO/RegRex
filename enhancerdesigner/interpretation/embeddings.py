"""Layer embedding extraction for sequence-to-function models.

Uses PyTorch forward hooks to capture activations from any named module
inside a :class:`~enhancerdesigner.models.base.BaseModel`.
"""

from __future__ import annotations

import torch
from tqdm import tqdm

from enhancerdesigner.interpretation.utils import prepare_onehot
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def extract_layer_embeddings(
    model: BaseModel,
    x: torch.Tensor,
    layer_name: str,
    species: str | None = None,
    batch_size: int = 8,
    output_index: int = 0,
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
        :meth:`BaseModel.list_layers`).
    species
        Species head for multi-species models.
    batch_size
        Number of sequences per forward pass.
    output_index
        Which element to extract when a layer returns a tuple or list
        (e.g. many transformer blocks return
        ``(hidden_states, attention_weights, ...)``).  Set to ``0``
        (default) for hidden states, ``1`` for attention weights, etc.
        Ignored when the layer output is a plain tensor.

    Returns
    -------
    Concatenated activations from the requested layer, shape
    ``(B, ...)`` where the trailing dimensions depend on the layer.

    Raises
    ------
    ValueError
        If ``layer_name`` is not found in the model.
    IndexError
        If ``output_index`` is out of range for a tuple/list output.
    TypeError
        If the selected element is not a tensor.
    """
    # Validate layer name
    module_dict = dict(model.named_modules())
    if layer_name not in module_dict:
        if hasattr(model, "list_layers"):
            available = model.list_layers()
        else:
            available = list(module_dict.keys())
        raise ValueError(f"Layer {layer_name!r} not found in model. Available layers (last 10): {available[-10:]}")

    target_module = module_dict[layer_name]

    # Infer model device so we can move each batch lazily (avoid moving the
    # entire sequence tensor to GPU at once, which would OOM on large datasets)
    model_device = next(model.parameters()).device
    B = x.shape[0]

    model.eval()
    results: list[torch.Tensor] = []
    captured: list[torch.Tensor] = []

    def _hook_fn(module: torch.nn.Module, input: tuple, output: torch.Tensor | tuple | list) -> None:  # noqa: ARG001, A002
        if isinstance(output, (tuple, list)):
            if output_index >= len(output):
                raise IndexError(
                    f"output_index={output_index} is out of range for "
                    f"{layer_name!r} which returned a {type(output).__name__} "
                    f"of length {len(output)}"
                )
            selected = output[output_index]
        else:
            selected = output
        if not isinstance(selected, torch.Tensor):
            raise TypeError(
                f"Hook on {layer_name!r} captured a non-tensor output of "
                f"type {type(selected).__name__} (at index {output_index}). "
                "Only tensor outputs are supported."
            )
        captured.append(selected.detach())

    n_batches = (B + batch_size - 1) // batch_size
    for start in tqdm(range(0, B, batch_size), total=n_batches, desc="Embeddings", unit="batch"):
        end = min(start + batch_size, B)
        # Move only the current batch to device, then one-hot encode
        batch = prepare_onehot(x[start:end].to(model_device), model).detach()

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
        results.append(captured[-1].cpu())

    return torch.cat(results, dim=0)
