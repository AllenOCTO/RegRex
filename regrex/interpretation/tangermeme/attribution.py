"""
Attribution methods for model interpretability.

Wraps tangermeme's attribution methods for use with RegRex models.
"""

import torch
from omegaconf import DictConfig
from tangermeme.deep_lift_shap import deep_lift_shap as _tangermeme_deep_lift_shap

from regrex.interpretation.utils import concrete_base_mask, make_baselines, scored_positions
from regrex.models import tracks as track_helpers
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import indices_to_onehot

from .inputs import decode_onehot_input, with_placeholder_bases
from .wrappers import CONTENT_MASK, SEQUENCE_CODES, TangermemeWrapper, unwrap_model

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
    dinucleotide-shuffled references. Every position must be a base, N or padding in the
    canonical encoding. N and padding are held fixed in the references, score zero and reach
    the model as encoded: tangermeme itself sees a placeholder base there, which
    :class:`~regrex.interpretation.tangermeme.wrappers.TangermemeWrapper` replaces with the
    canonical row before the model runs. Fill is identified by ``content_mask``, never by
    nucleotide value; positions it marks as fill are also held fixed and score zero.

    Args:
        model: A :class:`~regrex.models.base.BaseModel`, reached through its differentiable
            ``forward_onehot`` path. Plain modules that accept ``(B, 4, L)`` also work but
            cannot validate ``target`` or take a content mask.
        X: One-hot sequences in tangermeme's channels-first layout ``(B, 4, L)`` in the
            canonical encoding: A/C/G/T, N or padding.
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
        ValueError: If ``X`` has the wrong shape or a row that is neither a canonical base,
            N nor padding, or ``target`` is out of range for the species.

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
    integer = decode_onehot_input(X, caller="deep_lift_shap")  # (B, L)
    n_sequences, seq_len = integer.shape
    if content_mask is not None and content_mask.shape != (n_sequences, seq_len):
        msg = f"content_mask must be (B, L) = {(n_sequences, seq_len)}; got {tuple(content_mask.shape)}"
        logger.error(msg)
        raise ValueError(msg)

    base_model = unwrap_model(model)
    if isinstance(base_model, BaseModel):
        track_names = base_model.track_names_for_species(species)  # validates the species
    elif content_mask is not None:
        logger.warning("%s is not a BaseModel; content_mask cannot be forwarded to it.", type(model).__name__)
        content_mask = None

    concrete = concrete_base_mask(integer)  # (B, L), A/C/G/T
    fixed = ~concrete  # (B, L), N or padding: never shuffled or scored, restored for the model
    scored = concrete if content_mask is None else scored_positions(integer, content_mask.detach().cpu())

    # References shuffle only scored positions, so N, padding and fill stay identical to the
    # input and contribute nothing to the convergence sum, as in the native methods.
    # tangermeme validates every column as one base, so N and padding travel as a
    # placeholder base and are restored by the wrapper from the sequence codes.
    seed = random_state if random_state is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())
    references = torch.stack(
        [
            with_placeholder_bases(
                make_baselines(
                    integer[b], "dinucleotide_shuffle", num_baselines=n_shuffles, seed=seed + b, scored=scored[b]
                ),
                fixed[b],
            )
            for b in range(n_sequences)
        ]
    )  # (B, R, L, 4)
    references = references.permute(0, 1, 3, 2).contiguous()  # (B, R, 4, L)
    X_tangermeme = with_placeholder_bases(indices_to_onehot(integer), fixed).permute(0, 2, 1).contiguous()  # (B, 4, L)

    extra_inputs: list[str] = []
    extra_args: list[torch.Tensor] = []
    if content_mask is not None:
        extra_inputs.append(CONTENT_MASK)
        extra_args.append(content_mask.detach().cpu().bool())
    if fixed.any():
        extra_inputs.append(SEQUENCE_CODES)
        extra_args.append(integer)

    # A plain module receives tangermeme's own layout; a user's wrapper keeps its config.
    wrapper_config = None if isinstance(model, TangermemeWrapper) else DictConfig({"transpose_input": False})
    wrapped_model = TangermemeWrapper(
        model, wrapper_config, species=species, sum_bins=True, sum_tracks=target is None, extra_inputs=extra_inputs
    )
    if target is not None and isinstance(base_model, BaseModel):
        _validate_target(base_model, target, species, track_names, wrapped_model, X_tangermeme[:1], extra_args)

    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
        mem_allocated = torch.cuda.memory_allocated() / 1e9
        mem_reserved = torch.cuda.memory_reserved() / 1e9
        logger.info(f"Pre-attribution GPU memory: {mem_allocated:.2f} GB allocated, {mem_reserved:.2f} GB reserved")

    logger.info(
        f"Computing DeepLIFT/SHAP attributions: n_shuffles={n_shuffles}, target={target}, species={species}, "
        f"device={device}, scored positions={int(scored.sum())}/{scored.numel()}"
    )

    attributions = _tangermeme_deep_lift_shap(
        model=wrapped_model,
        X=X_tangermeme,
        args=tuple(extra_args) if extra_args else None,
        target=0 if target is None else target,
        references=references,
        n_shuffles=n_shuffles,
        batch_size=batch_size,
        random_state=random_state,
        device=device,
        verbose=True,
    )

    attributions = attributions.to(torch.float32)
    attributions[~scored.unsqueeze(1).expand_as(attributions)] = 0.0

    logger.info(f"Computed attributions with shape: {tuple(attributions.shape)}")
    return attributions


def _validate_target(
    base_model: BaseModel,
    target: int,
    species: str,
    track_names: list[str],
    wrapped_model: TangermemeWrapper,
    probe_input: torch.Tensor,
    probe_args: list[torch.Tensor],
) -> None:
    """Check ``target`` against the species' tracks, or against the model output when none are named.

    A model can emit tracks without naming them, for example AlphaGenome loaded with its
    pretrained head and no track metadata; ``target_names`` is then empty although every
    index below the head's width is valid. One forward of the explained sequence through the
    wrapper gives the actual track count. The wrapper reduces to ``(1, C)``.
    """
    if track_names:
        base_model.validate_track_indices([target], species)
        return
    logger.info("%s names no tracks for %r; validating target against its output.", type(base_model).__name__, species)
    try:
        device = next(base_model.parameters()).device
    except StopIteration:
        device = probe_input.device
    with torch.no_grad():
        out = wrapped_model(probe_input.to(device), *(arg[:1].to(device) for arg in probe_args))
    if out.dim() != 2:
        msg = f"Expected the wrapped model to reduce to (1, C); got {tuple(out.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    track_helpers.validate_track_indices([target], out.shape[-1])
