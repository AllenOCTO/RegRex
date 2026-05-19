"""Layer embedding extraction for sequence-to-function models.

Uses PyTorch forward hooks to capture activations from any named module
inside a :class:`~enhancerdesigner.models.base.BaseModel`.
"""

from __future__ import annotations

from typing import Literal

import torch

from enhancerdesigner.data.base import BaseSequenceData
from enhancerdesigner.interpretation.utils import eval_mode
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def extract_layer_embeddings(
    model: BaseModel,
    x: BaseSequenceData,
    layer_name: str,
    species: str | None = None,
    batch_size: int = 8,
    output_index: int = 0,
    padding_mode: Literal["random", "N"] = "random",
) -> torch.Tensor:
    """Extract activations from a named layer for all input sequences.

    Sequences are processed in batches that are streamed to the model's
    device one at a time via
    :meth:`~enhancerdesigner.data.base.BaseSequenceData.iter_onehot_batches`,
    and captured activations are moved back to CPU after each batch to
    bound GPU memory usage.

    Parameters
    ----------
    model
        Any model implementing :class:`BaseModel`.
    x
        A :class:`~enhancerdesigner.data.base.BaseSequenceData` instance.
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
    padding_mode
        How to pad sequences shorter than the model input length. Passed to
        :func:`prepare_onehot` and ultimately to :func:`pad_sequence`. See their
        documentation for details.

    Returns
    -------
    Concatenated activations on CPU, shape ``(B, ...)`` where the
    trailing dimensions depend on the layer.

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
        available = model.list_layers()
        raise ValueError(f"Layer {layer_name!r} not found in model. Available layers (last 10): {available[-10:]}")

    target_module = module_dict[layer_name]

    # Fail fast if the data container was bound to a different model:
    # iter_onehot_batches uses the cached input_length / bin_size /
    # device, which would silently produce wrong-shape inputs or
    # device errors otherwise.
    x.assert_compatible_with(model)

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

    handle = target_module.register_forward_hook(_hook_fn)
    try:
        with eval_mode(model):
            for _start, _end, batch in x.iter_onehot_batches(batch_size, desc="Embeddings"):
                captured.clear()
                with torch.no_grad():
                    model.forward_onehot(batch, species=species)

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
                # Drop GPU references for this batch before the next forward
                # pass allocates new activations.
                captured.clear()
                del batch
    finally:
        handle.remove()
        # Free the captured-list closure reference and reclaim any
        # fragmented allocator blocks before returning to the caller.
        captured.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return torch.cat(results, dim=0)
