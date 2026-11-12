"""
Attribution methods for model interpretability.

Wraps tangermeme's attribution methods for use with RegRex models.
"""

import contextlib
import io

import torch
from omegaconf import DictConfig
from tangermeme.deep_lift_shap import deep_lift_shap as _tangermeme_deep_lift_shap

from regrex.interpretation.utils import concrete_base_mask, make_baselines, scored_positions
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX

from .inputs import require_scorable_onehot
from .wrappers import CONTENT_MASK, TangermemeWrapper

logger = setup_logger(__name__)


def deep_lift_shap(
    model: torch.nn.Module,
    X: torch.Tensor,
    target: int | None = None,
    n_shuffles: int = 20,
    batch_size: int = 32,
    random_state: int | None = None,
    device: str = "cuda",
    species: str = "human",
    content_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute DeepLIFT/SHAP attributions using tangermeme.

    Importance scores compare the model prediction on each sequence with its predictions on
    dinucleotide-shuffled references. Every position must be a base or N: padded input is
    refused with an error that lists the caller's options. N positions, and positions a
    ``content_mask`` marks as fill, are held fixed in the references and score zero.

    Args:
        model: A :class:`~regrex.models.base.BaseModel`, reached through its differentiable
            ``forward_onehot`` path. Plain modules that accept ``(B, 4, L)`` also work but
            cannot validate ``target`` or take a content mask.
        X: One-hot sequences in tangermeme's channels-first layout ``(B, 4, L)``, A/C/G/T or N.
        target: Track index to explain. ``None`` explains the sum over all tracks of the
            selected species.
        n_shuffles: Number of dinucleotide-shuffled references per sequence.
        batch_size: Number of sequence-reference pairs per forward pass.
        random_state: Seed for the shuffles; ``None`` draws one from the global torch RNG.
        device: Device to use ('cuda' or 'cpu')
        species: For multi-species models, which species to compute attributions for
        content_mask: Optional boolean ``(B, L)`` mask, True for biological content. Handed
            to a BaseModel that declares ``consumes_content_mask`` with every evaluated row,
            input or reference; fill positions are neither shuffled nor scored. Other models
            cannot take it; it is then ignored with a warning.

    Returns:
        Attribution scores, shape ``(B, 4, L)``, float32, on the CPU.
        Positive values indicate nucleotides that increase the prediction.

    Raises:
        ValueError: If ``X`` has the wrong shape or any padding or non-one-hot position, or
            ``target`` is out of range for the species.

    Examples:
        >>> from regrex.interpretation import deep_lift_shap
        >>>
        >>> # Load model
        >>> model = EnformerLightningModule.load_from_checkpoint('model.ckpt')
        >>>
        >>> # Compute attributions for specific output
        >>> attr = deep_lift_shap(model, X, target=0, random_state=42)
        >>>
        >>> # Find most important positions
        >>> importance = attr.abs().sum(dim=1)  # Sum across nucleotides
        >>> top_positions = importance.argmax(dim=1)
    """
    integer = require_scorable_onehot(X, caller="deep_lift_shap")  # (B, L)
    n_sequences, seq_len = integer.shape
    if content_mask is not None and content_mask.shape != (n_sequences, seq_len):
        msg = f"content_mask must be (B, L) = {(n_sequences, seq_len)}; got {tuple(content_mask.shape)}"
        logger.error(msg)
        raise ValueError(msg)

    base_model = model.model if isinstance(model, TangermemeWrapper) else model
    if isinstance(base_model, BaseModel):
        base_model.track_names_for_species(species)  # validates the species
        if target is not None:
            base_model.validate_track_indices([target], species)
    elif content_mask is not None:
        logger.warning("%s is not a BaseModel; content_mask cannot be forwarded to it.", type(model).__name__)
        content_mask = None

    concrete = concrete_base_mask(integer)  # (B, L), A/C/G/T
    scored = concrete if content_mask is None else scored_positions(integer, content_mask.detach().cpu())

    # References shuffle only scored positions, so N and fill stay identical to the input
    # and contribute nothing to the convergence sum, as in the native methods.
    seed = random_state if random_state is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())
    references = torch.stack(
        [
            make_baselines(
                integer[b], "dinucleotide_shuffle", num_baselines=n_shuffles, seed=seed + b, scored=scored[b]
            )
            for b in range(n_sequences)
        ]
    )  # (B, R, L, 4)
    references = references.permute(0, 1, 3, 2).contiguous()  # (B, R, 4, L)

    extra_inputs = () if content_mask is None else (CONTENT_MASK,)
    extra_args = None if content_mask is None else (content_mask.detach().cpu().bool(),)

    # A plain module receives tangermeme's own layout; a user's wrapper keeps its config.
    wrapper_config = None if isinstance(model, TangermemeWrapper) else DictConfig({"transpose_input": False})
    wrapped_model = TangermemeWrapper(
        model, wrapper_config, species=species, sum_bins=True, sum_tracks=target is None, extra_inputs=extra_inputs
    )

    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
        mem_allocated = torch.cuda.memory_allocated() / 1e9
        mem_reserved = torch.cuda.memory_reserved() / 1e9
        logger.info(f"Pre-attribution GPU memory: {mem_allocated:.2f} GB allocated, {mem_reserved:.2f} GB reserved")

    logger.info(
        f"Computing DeepLIFT/SHAP attributions: n_shuffles={n_shuffles}, target={target}, species={species}, "
        f"device={device}, scored positions={int(scored.sum())}/{scored.numel()}"
    )

    # tangermeme's one-hot validation wants every column to sum to 1, which N fails; only_warn
    # downgrades that to a message printed to stdout, which is captured and logged instead.
    has_n = bool((integer == N_INDEX).any())
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured) if has_n else contextlib.nullcontext():
        attributions = _tangermeme_deep_lift_shap(
            model=wrapped_model,
            X=X.detach().cpu().to(torch.float32),
            args=extra_args,
            target=0 if target is None else target,
            references=references,
            n_shuffles=n_shuffles,
            batch_size=batch_size,
            random_state=random_state,
            only_warn=has_n,
            device=device,
            verbose=True,
        )
    if captured.getvalue():
        logger.debug("tangermeme validation on N positions: %s", captured.getvalue().strip())

    attributions = attributions.to(torch.float32)
    attributions[~scored.unsqueeze(1).expand_as(attributions)] = 0.0

    logger.info(f"Computed attributions with shape: {tuple(attributions.shape)}")
    return attributions
