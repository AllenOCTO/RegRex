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
from regrex.utils.sequence_encoding import NUM_BASES, PADDING_INDEX, indices_to_onehot, one_hot_to_indices

from .wrappers import CONTENT_MASK, PAD_POSITIONS, TangermemeWrapper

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
    dinucleotide-shuffled references. Only A/C/G/T positions are shuffled and scored: N stays
    ``ONEHOT_N`` and padding stays ``ONEHOT_PAD`` in both the explained input and every
    reference, and their attributions are zero.

    Args:
        model: A :class:`~regrex.models.base.BaseModel`, reached through its differentiable
            ``forward_onehot`` path. Plain modules that accept ``(B, 4, L)`` also work but
            cannot validate ``target`` or take a content mask.
        X: One-hot sequences in tangermeme's channels-first layout ``(B, 4, L)``, in the
            canonical encoding from :mod:`regrex.utils.sequence_encoding`.
        target: Track index to explain. ``None`` explains the sum over all tracks of the
            selected species.
        n_shuffles: Number of dinucleotide-shuffled references per sequence.
        batch_size: Number of sequence-reference pairs per forward pass.
        random_state: Seed for the shuffles; ``None`` draws one from the global torch RNG.
        device: Device to use ('cuda' or 'cpu')
        species: For multi-species models, which species to compute attributions for
        content_mask: Optional boolean ``(B, L)`` mask, True for biological content. Handed
            to a BaseModel that declares ``consumes_content_mask`` with every evaluated row,
            input or reference, and fill positions are neither shuffled nor scored. Other
            models cannot take it; it is then ignored with a warning.

    Returns:
        Attribution scores, shape ``(B, 4, L)``, float32, on the CPU.
        Positive values indicate nucleotides that increase the prediction.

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
    if X.dim() != 3 or X.size(1) != NUM_BASES:
        msg = f"X must be one-hot in channels-first layout (B, {NUM_BASES}, L); got {tuple(X.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    n_sequences, _, seq_len = X.shape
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

    # Decode to the canonical integer encoding: this is where N and padding are recognised.
    channels_last = X.detach().cpu().transpose(1, 2)  # (B, L, 4)
    integer = torch.from_numpy(one_hot_to_indices(channels_last)).to(torch.long)  # (B, L)
    if not torch.equal(indices_to_onehot(integer), channels_last.to(torch.float32)):
        logger.warning("X has rows that are not canonical one-hot, N or padding; they were binarised by argmax.")

    concrete = concrete_base_mask(integer)  # (B, L), A/C/G/T
    scored = concrete if content_mask is None else scored_positions(integer, content_mask.detach().cpu())
    pad_positions = integer == PADDING_INDEX  # (B, L)

    # tangermeme validates X and references as strictly binary. N is already all-zero;
    # padding rows are zeroed here and restored by the wrapper before the model runs.
    x_binary = indices_to_onehot(integer)  # (B, L, 4)
    x_binary[pad_positions] = 0.0
    x_binary = x_binary.permute(0, 2, 1).contiguous()  # (B, 4, L)

    seed = random_state if random_state is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())
    references = torch.stack(
        [
            make_baselines(
                integer[b], "dinucleotide_shuffle", num_baselines=n_shuffles, seed=seed + b, scored=scored[b]
            )
            for b in range(n_sequences)
        ]
    )  # (B, R, L, 4); N and padding rows equal the input's
    references[pad_positions.unsqueeze(1).expand(-1, n_shuffles, -1)] = 0.0
    references = references.permute(0, 1, 3, 2).contiguous()  # (B, R, 4, L)

    extra_inputs: list[str] = []
    extra_args: list[torch.Tensor] = []
    if content_mask is not None:
        extra_inputs.append(CONTENT_MASK)
        extra_args.append(content_mask.detach().cpu().bool())
    if pad_positions.any():
        extra_inputs.append(PAD_POSITIONS)
        extra_args.append(pad_positions)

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

    # With N or padding present, tangermeme's one-hot validation fails its column-sum check;
    # only_warn downgrades that to a message printed to stdout, which is captured and logged.
    has_unscored = bool((~concrete).any())
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured) if has_unscored else contextlib.nullcontext():
        attributions = _tangermeme_deep_lift_shap(
            model=wrapped_model,
            X=x_binary,
            args=tuple(extra_args) or None,
            target=0 if target is None else target,
            references=references,
            n_shuffles=n_shuffles,
            batch_size=batch_size,
            random_state=random_state,
            only_warn=has_unscored,
            device=device,
            verbose=True,
        )
    if captured.getvalue():
        logger.debug("tangermeme validation on ambiguous positions: %s", captured.getvalue().strip())

    attributions = attributions.to(torch.float32)
    attributions[~scored.unsqueeze(1).expand_as(attributions)] = 0.0

    logger.info(f"Computed attributions with shape: {tuple(attributions.shape)}")
    return attributions
