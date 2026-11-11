"""
Model wrappers for interpretability analysis.

Tangermeme drives a module with float one-hot input in channels-first layout ``(B, 4, L)``
and, for DeepLIFT, expects ``(B, n_targets)`` back. RegRex models expose the integer path
``forward(B, L)`` and the differentiable one-hot path ``forward_onehot(B, L, 4)``; only the
latter fits. :class:`TangermemeWrapper` bridges the two.
"""

from collections.abc import Sequence
from typing import cast

import torch
import torch.nn as nn
from omegaconf import DictConfig

from regrex.models.base import BaseModel
from regrex.models.forward import forward_onehot_with_content_mask
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES, ONEHOT_PAD

logger = setup_logger(__name__)

#: Auxiliary per-row inputs the wrapper understands. tangermeme passes them positionally
#: after ``X`` (its ``args``), indexed with the same rows as ``X``, so every evaluated
#: sequence, input or reference, travels with its own values.
CONTENT_MASK = "content_mask"
PAD_POSITIONS = "pad_positions"
_EXTRA_INPUTS = (CONTENT_MASK, PAD_POSITIONS)


class TangermemeWrapper(nn.Module):
    """
    Present a model to tangermeme.

    The wrapped model is a real child module: tangermeme registers its DeepLIFT rescale-rule
    hooks with `model.apply(...)`, which only reaches nonlinear layers that are visible in
    the module tree, and `.to(device)` must move the parameters.

    A `BaseModel` is reached through
    `forward_onehot_with_content_mask()` on channels-last
    `(B, L, 4)` input, with the species head selected by `species`. Any other module is
    called with the tensor transposed when `transpose_input` is set, else unchanged, and a
    species-keyed dict output is resolved with `species`.

    Args:
        model: The model to wrap. Wrapping a `TangermemeWrapper` unwraps it first, so the
            options below always apply to the underlying model.
        config: Wrapper configuration from the model config. Keys: `transpose_input`
            (default True; only used for non-BaseModel modules) and `disable_checkpointing`
            (default True; gradient checkpointing is incompatible with DeepLIFT/SHAP).
            Defaults to the unwrapped model's config when re-wrapping, else to the defaults.
        species: Species head for multi-species models; single-species models ignore it.
        sum_bins: Reduce `(B, output_bins, C)` to `(B, C)` by summing bins, which is
            what tangermeme's DeepLIFT convergence check requires.
        sum_tracks: Additionally sum the tracks to `(B, 1)`: the "explain the whole
            output" target.
        extra_inputs: Names, in order, of the auxiliary ``(B, L)`` inputs tangermeme passes
            after ``X``. ``"content_mask"`` (True marks biological content) is handed to a
            BaseModel that declares ``consumes_content_mask``; other models cannot take it.
            ``"pad_positions"`` (True marks padding) restores
            :data:`~regrex.utils.sequence_encoding.ONEHOT_PAD` at those positions before the
            model runs, because tangermeme only accepts binary rows; gradients there are zero
            by construction.
    """

    model: nn.Module

    def __init__(
        self,
        model: nn.Module,
        config: DictConfig | None = None,
        *,
        species: str | None = "human",
        sum_bins: bool = False,
        sum_tracks: bool = False,
        extra_inputs: Sequence[str] = (),
    ):
        super().__init__()
        if isinstance(model, TangermemeWrapper):
            config = model.config if config is None else config
            model = model.model
        unknown = set(extra_inputs) - set(_EXTRA_INPUTS)
        if unknown:
            msg = f"Unknown wrapper inputs {sorted(unknown)}; choose from {list(_EXTRA_INPUTS)}."
            logger.error(msg)
            raise ValueError(msg)
        if CONTENT_MASK in extra_inputs and not isinstance(model, BaseModel):
            msg = f"content_mask requires a BaseModel; {type(model).__name__} has no forward_onehot path."
            logger.error(msg)
            raise TypeError(msg)
        self.model = model
        self.extra_inputs = tuple(extra_inputs)
        self.config: DictConfig = DictConfig({}) if config is None else config
        self.species = species
        self.sum_bins = sum_bins or sum_tracks
        self.sum_tracks = sum_tracks

        # Disable gradient checkpointing if specified (incompatible with DeepLIFT/SHAP)
        if self.config.get("disable_checkpointing", True):
            self._disable_checkpointing()

    def _disable_checkpointing(self) -> None:
        """Disable gradient checkpointing by delegating to the model."""
        disable = getattr(self.model, "disable_gradient_checkpointing", None)
        if callable(disable):
            logger.info("Disabling gradient checkpointing for interpretability...")
            disable()

    def forward(self, x: torch.Tensor, *extra: torch.Tensor) -> torch.Tensor:
        """
        Run the model on tangermeme's ``(B, 4, L)`` batch and reduce its output.

        Args:
            x: Input tensor from tangermeme, shape (batch, 4, length)
            *extra: The auxiliary inputs named in ``extra_inputs``, in order. tangermeme
                casts them to the model dtype, so masks arrive as 0/1 floats.

        Returns:
            Model predictions for the selected species: ``(B, output_bins, C)``, or ``(B, C)``
            with ``sum_bins``, or ``(B, 1)`` with ``sum_tracks``.
        """
        if x.dim() != 3 or x.size(1) != NUM_BASES:
            msg = f"tangermeme input must be (B, {NUM_BASES}, L); got {tuple(x.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        if len(extra) != len(self.extra_inputs):
            msg = f"Expected {len(self.extra_inputs)} auxiliary inputs {self.extra_inputs}, got {len(extra)}"
            logger.error(msg)
            raise ValueError(msg)
        aux = dict(zip(self.extra_inputs, extra, strict=True))
        content_mask = aux.get(CONTENT_MASK)
        pad_positions = aux.get(PAD_POSITIONS)
        if pad_positions is not None:
            pad_row = torch.tensor(ONEHOT_PAD, dtype=x.dtype, device=x.device).view(1, NUM_BASES, 1)
            x = torch.where(pad_positions.bool().unsqueeze(1), pad_row, x)  # (B, 4, L)

        out: torch.Tensor
        if isinstance(self.model, BaseModel):
            out = forward_onehot_with_content_mask(
                self.model,
                x.transpose(1, 2),  # (B, L, 4)
                species=self.species,
                content_mask=None if content_mask is None else content_mask.bool(),
            )
        else:
            if self.config.get("transpose_input", True):
                x = x.transpose(1, 2)  # (batch, length, 4)
            raw = cast(torch.Tensor | dict[str, torch.Tensor], self.model(x))
            if isinstance(raw, dict):
                if self.species not in raw:
                    msg = f"Species {self.species!r} not in model output. Available: {list(raw)}"
                    logger.error(msg)
                    raise ValueError(msg)
                raw = raw[self.species]
            out = raw

        if self.sum_bins and out.dim() == 3:  # (B, output_bins, C) -> (B, C)
            out = out.sum(dim=1)
        if self.sum_tracks:
            out = out.sum(dim=-1, keepdim=True)  # (B, 1)
        return out


def load_model_for_tangermeme(checkpoint_path: str, model_config: DictConfig, device: str = "cpu") -> nn.Module:
    """
    Load a model from checkpoint and wrap it for interpretability.

    Args:
        checkpoint_path: Path to checkpoint file
        model_config: Model configuration from Hydra
        device: Device to load model on

    Returns:
        Wrapped model ready for interpretability analysis
    """
    import importlib

    logger.info(f"Loading checkpoint from: {checkpoint_path}")

    # Dynamically import model class
    module_path, class_name = model_config.model_class.rsplit(".", 1)
    module = importlib.import_module(module_path)
    model_class = getattr(module, class_name)

    # Load checkpoint with weights_only=False (PyTorch 2.6 compatibility for OmegaConf objects)
    base_model = model_class.load_from_checkpoint(checkpoint_path, weights_only=False)
    base_model.eval()

    # Wrap model if needed
    if model_config.get("requires_wrapper", False):
        logger.info("Wrapping model for interpretability...")
        model = TangermemeWrapper(base_model, model_config.wrapper)
    else:
        model = base_model

    model.eval()
    model = model.to(device)

    logger.info(f"Model loaded successfully. Using device: {device}")

    return model
