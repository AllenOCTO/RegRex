"""Layer embedding extraction for sequence-to-function models.

Uses PyTorch forward hooks to capture activations from any named module
inside a [`BaseModel`][regrex.models.base.BaseModel].
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, NoReturn

import torch

from regrex.data.inputs.base import BaseSequenceData
from regrex.interpretation.utils import eval_mode
from regrex.models.base import BaseModel
from regrex.models.pooling import masked_mean
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def extract_layer_embeddings(
    model: BaseModel,
    x: BaseSequenceData,
    layer_name: str,
    species: str | None = None,
    batch_size: int = 8,
    output_index: int = 0,
) -> torch.Tensor:
    """Extract activations from a named layer for all input sequences.

    Sequences are processed in batches that are streamed to the model's
    device one at a time via
    [`iter_onehot_batches()`][regrex.data.inputs.base.BaseSequenceData.iter_onehot_batches],
    and captured activations are moved back to CPU after each batch to
    bound GPU memory usage.

    Parameters
    ----------
    model
        Any model implementing `BaseModel`.
    x
        A [`BaseSequenceData`][regrex.data.inputs.base.BaseSequenceData] instance.
    layer_name
        Fully-qualified name of the submodule to hook (as returned by
        `BaseModel.list_layers()`).
    species
        Species head for multi-species models.
    batch_size
        Number of sequences per forward pass.
    output_index
        Which element to extract when a layer returns a tuple or list
        (e.g. many transformer blocks return
        `(hidden_states, attention_weights, ...)`).  Set to `0`
        (default) for hidden states, `1` for attention weights, etc.
        Ignored when the layer output is a plain tensor.

    Returns
    -------
    Concatenated activations on CPU, shape `(N, ...)` where the
    trailing dimensions depend on the layer.

    Raises
    ------
    ValueError
        If `layer_name` is not found in the model.
    IndexError
        If `output_index` is out of range for a tuple/list output.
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


LayerLayout = Literal["channels_first", "channels_last"]
_LAYOUTS: tuple[str, ...] = ("channels_first", "channels_last")


def _fail(message: str, error: type[Exception] = ValueError) -> NoReturn:
    logger.error(message)
    raise error(message)


def extract_pooled_embeddings(
    model: BaseModel,
    x: BaseSequenceData,
    layers: Mapping[str, LayerLayout],
    species: str | None = None,
    batch_size: int = 8,
) -> dict[str, torch.Tensor]:
    """Average each layer's activations over the bins that hold sequence content.

    One vector per sequence and layer: the mean over the bins that overlap the
    sequence's content (`x.content_mask`), ignoring the bins that hold only the
    fill padding a short sequence to the model's input length. Bins at the content
    edge count, so an element shorter than a bin still has one.
    All layers are captured in the same forward pass and pooled inside the hook,
    so full `(B, channels, bins)` activations are never kept.

    Parameters
    ----------
    model
        Any model implementing `BaseModel`.
    x
        Sequences encoded for `model`, for example by `SequenceData.from_model()`.
    layers
        Maps each layer name (from `model.list_layers()`) to the layout of its
        3-D output: `"channels_first"` for `(B, channels, bins)`, typical of
        convolutions, or `"channels_last"` for `(B, bins, channels)`, typical of
        transformer blocks. The bins must tile the whole input, so
        `input_length` must be a multiple of `bins`.
    species
        Species head for multi-species models.
    batch_size
        Number of sequences per forward pass.

    Returns
    -------
    For each layer, a CPU `float32` tensor of shape `(N, channels)`.

    Raises
    ------
    ValueError
        If a layer is unknown, a layout is not one of the two above, a layer's
        bins do not tile the input (for example a centre-cropped layer).
    TypeError
        If a layer does not output a 3-D tensor.
    """
    if not layers:
        _fail("Pass at least one layer to pool.")
    module_dict = dict(model.named_modules())
    unknown = [name for name in layers if name not in module_dict]
    if unknown:
        _fail(f"Layers {unknown} not found in model; list the available names with model.list_layers().")
    bad_layouts = {name: layout for name, layout in layers.items() if layout not in _LAYOUTS}
    if bad_layouts:
        _fail(f"Unknown layouts {bad_layouts}; use one of {_LAYOUTS}.")
    x.assert_compatible_with(model)

    input_length = model.input_length
    content_mask = x.content_mask  # (N, input_length)
    batch_mask: list[torch.Tensor] = []  # content mask of the current batch, on its device
    pooled: dict[str, list[torch.Tensor]] = {name: [] for name in layers}

    def _make_hook(name: str, layout: LayerLayout):
        def _hook(module: torch.nn.Module, input: tuple, output: object) -> None:  # noqa: ARG001, A002
            if not isinstance(output, torch.Tensor) or output.ndim != 3:
                shape = tuple(output.shape) if isinstance(output, torch.Tensor) else type(output).__name__
                _fail(f"Layer {name!r} must output a 3-D tensor to pool over bins, got {shape}.", TypeError)
            activation = output if layout == "channels_first" else output.transpose(1, 2)  # (B, channels, bins)
            n_bins = activation.shape[-1]
            if input_length % n_bins:
                _fail(
                    f"Layer {name!r} has {n_bins} bins, which do not tile the {input_length} bp input; "
                    f"check its layout ({layout!r}) or pick a layer that is not cropped."
                )
            mask = batch_mask[0]  # (B, input_length)
            bin_mask = mask.reshape(mask.shape[0], n_bins, input_length // n_bins).any(dim=-1)  # (B, bins)
            values = masked_mean(activation.float(), bin_mask[:, None, :], dim=-1)  # (B, channels)
            pooled[name].append(values.cpu())

        return _hook

    handles = [module_dict[name].register_forward_hook(_make_hook(name, layout)) for name, layout in layers.items()]
    try:
        with eval_mode(model), torch.no_grad():
            for start, end, batch in x.iter_onehot_batches(batch_size, desc="Pooled embeddings"):
                batch_mask[:] = [content_mask[start:end].to(batch.device)]
                counts = {name: len(values) for name, values in pooled.items()}
                model.forward_onehot(batch, species=species)
                missed = sorted(name for name, values in pooled.items() if len(values) != counts[name] + 1)
                if missed:
                    _fail(f"Layers {missed} did not run exactly once in the forward pass.", RuntimeError)
    finally:
        for handle in handles:
            handle.remove()
    return {name: torch.cat(values) for name, values in pooled.items()}
