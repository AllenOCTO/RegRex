"""
Attribution methods for model interpretability.

Wraps tangermeme's attribution methods for use with RegRex models.
"""

import copy
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal, get_args

import torch
import torch.nn as nn
from omegaconf import DictConfig
from tangermeme.deep_lift_shap import deep_lift_shap as _tangermeme_deep_lift_shap
from tangermeme.predict import predict as _tangermeme_predict
from tqdm import tqdm

from regrex.interpretation.utils import concrete_base_mask, eval_mode, make_baselines, scored_positions
from regrex.models import tracks as track_helpers
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import indices_to_onehot

from .inputs import decode_onehot_input, with_placeholder_bases
from .wrappers import CONTENT_MASK, SEQUENCE_CODES, TangermemeWrapper, gradient_checkpointing_disabled, unwrap_model

logger = setup_logger(__name__)

Completeness = Literal["report", "strict", "off"]
COMPLETENESS_MODES: tuple[str, ...] = get_args(Completeness)

#: Largest completeness residual, relative to the prediction difference it should equal
#: (floored at 1 in absolute terms), that ``completeness="strict"`` accepts. Matches the
#: absolute threshold tangermeme warns at.
COMPLETENESS_TOLERANCE = 1e-3

#: How many batch indices of sequences with non-finite residuals the completeness report lists.
_NON_FINITE_INDICES_SHOWN = 10

#: Prediction difference below which the completeness residual stops being relative. The gap
#: is divided by ``max(|prediction difference|, COMPLETENESS_DIFFERENCE_FLOOR)``, so a
#: difference that is zero up to rounding does not turn rounding error into a large residual.
#:
#: The floor has a blind spot. Below it the residual is the absolute gap, and an absolute gap
#: shrinks with the model's output: the same incomplete attributions give a residual 100
#: times smaller when the output is 100 times smaller. A model whose summed output for the
#: target is well below 1 (normalised tracks, a single-bin head, an untrained model) therefore
#: passes the tolerance however incomplete its attributions are.
#: :func:`relative_completeness_residuals` measures the same gap on a scale that does not
#: depend on the output, and ``deep_lift_shap`` warns when it exceeds the tolerance although
#: the floored residual passed.
COMPLETENESS_DIFFERENCE_FLOOR = 1.0

#: Nonlinear modules tangermeme 1.0.4 replaces with the DeepLIFT rescale rule (its
#: ``_NON_LINEAR_OPS``). Other nonlinear leaves fall back to the plain gradient, so
#: attributions through them are gradient x (input - reference) and completeness suffers.
RESCALE_RULE_MODULES: frozenset[type[nn.Module]] = frozenset(
    {
        nn.ReLU,
        nn.ReLU6,
        nn.RReLU,
        nn.SELU,
        nn.CELU,
        nn.GELU,
        nn.SiLU,
        nn.Mish,
        nn.GLU,
        nn.ELU,
        nn.LeakyReLU,
        nn.Sigmoid,
        nn.Tanh,
        nn.Softplus,
        nn.Softshrink,
        nn.LogSigmoid,
        nn.PReLU,
        nn.MaxPool1d,
        nn.MaxPool2d,
        nn.Softmax,
    }
)

#: Leaf modules that are linear (or affine in eval mode), so the rescale rule is not needed.
LINEAR_LEAF_MODULES: frozenset[type[nn.Module]] = frozenset(
    {
        nn.Conv1d,
        nn.Conv2d,
        nn.ConvTranspose1d,
        nn.Linear,
        nn.Embedding,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.AvgPool1d,
        nn.AvgPool2d,
        nn.AdaptiveAvgPool1d,
        nn.AdaptiveAvgPool2d,
        nn.Dropout,
        nn.Dropout1d,
        nn.Identity,
        nn.Flatten,
        nn.Unflatten,
        nn.Upsample,
        nn.ZeroPad1d,
        nn.ConstantPad1d,
        nn.ReflectionPad1d,
        nn.ReplicationPad1d,
        nn.PixelShuffle,
    }
)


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
    completeness: Completeness = "report",
    completeness_tolerance: float = COMPLETENESS_TOLERANCE,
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

    DeepLIFT is exact only for operations tangermeme's rescale rule covers
    (:data:`RESCALE_RULE_MODULES`). Nonlinear leaf modules outside that set are reported
    with a warning before the run; nonlinearities applied as functions rather than modules
    cannot be seen this way. The completeness residual, how far the attributions of each
    sequence sum from the prediction difference they explain, is the check that covers
    both, and is reported by default (see ``completeness``). A small residual is a
    diagnostic, not proof that every operation has a valid rule.

    tangermeme keeps one activation pair per module, so each rescale-rule module may run once
    per forward pass. A module registered in several places is given a copy per registration
    for the run (:func:`shared_modules_separated`). One registration called several times,
    such as a single ``self.relu`` applied after two layers, cannot be separated. Every
    forward pass of the run is checked, and the second call is rejected before any score is
    returned (:func:`repeated_calls_rejected`); give each call its own module.

    Args:
        model: A :class:`~regrex.models.base.BaseModel`, reached through its differentiable
            ``forward_onehot`` path. Plain modules that accept ``(B, 4, L)`` also work but
            cannot validate ``target`` or be handed a content mask.
        X: One-hot sequences in tangermeme's channels-first layout ``(B, 4, L)`` in the
            canonical encoding: A/C/G/T, N or padding.
        target: Track index to explain. ``None`` explains the sum over all tracks of the
            selected species.
        n_shuffles: Number of dinucleotide-shuffled references per sequence.
        batch_size: Number of sequence-reference pairs per forward pass. It also bounds
            host memory: references are generated for ``ceil(batch_size / n_shuffles)``
            sequences at a time (see :func:`sequences_per_chunk`), never for the whole batch.
        random_state: Seed for the shuffles; ``None`` draws one from the global torch RNG
            and logs it, so the run can be repeated.
            Row ``b`` of ``X`` shuffles with ``random_state + b``, so a caller that explains
            row ``b`` of a larger input on its own passes ``random_state + b`` to match.
        device: Device to use ('cuda' or 'cpu'). The model is moved there before anything is
            run on it, the validation forwards included, and stays there afterwards.
        species: For multi-species models, which species to compute attributions for
        content_mask: Optional boolean ``(B, L)`` mask, True for biological content. Handed
            to a BaseModel that declares ``consumes_content_mask`` with every evaluated row,
            input or reference; fill positions are neither shuffled nor scored. Any other
            model, a BaseModel that does not consume masks or a plain module, runs without
            it, with a warning, but its fill positions are still held fixed in the references
            and score zero.
        completeness: ``"report"`` (default) logs the residuals; ``"strict"`` also raises
            when any residual exceeds ``completeness_tolerance``; ``"off"`` skips the extra
            forward passes (one per sequence and reference) the residuals need. A residual
            that is not finite, from a NaN or infinite prediction or attribution, is a
            warning under ``"report"`` and an error under ``"strict"``.
        completeness_tolerance: Largest residual ``"strict"`` accepts, relative to the
            prediction difference it should equal (floored at 1 in absolute terms). Below a
            prediction difference of 1 the residual is an absolute gap, which a model with
            small outputs keeps under any tolerance; ``"report"`` and ``"strict"`` therefore
            also log a warning, and do not raise, when the gap exceeds this fraction of the
            attributions themselves although the residual passed (see
            :data:`COMPLETENESS_DIFFERENCE_FLOOR`).

    Returns:
        Attribution scores, shape ``(B, 4, L)``, float32, on the CPU.
        Positive values indicate nucleotides that increase the prediction.

    Raises:
        ValueError: If ``X`` has the wrong shape or a row that is neither a canonical base,
            N nor padding, ``target`` is out of range for the species, a module is a subclass
            of a rescale-rule module, a rescale-rule module runs more than once per forward pass, or ``completeness`` is ``"strict"`` and a
            residual exceeds the tolerance or is not finite.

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
    if completeness not in COMPLETENESS_MODES:
        msg = f"completeness must be one of {COMPLETENESS_MODES}; got {completeness!r}"
        logger.error(msg)
        raise ValueError(msg)
    integer = decode_onehot_input(X, caller="deep_lift_shap")  # (B, L)
    n_sequences, seq_len = integer.shape
    if content_mask is not None and content_mask.shape != (n_sequences, seq_len):
        msg = f"content_mask must be (B, L) = {(n_sequences, seq_len)}; got {tuple(content_mask.shape)}"
        logger.error(msg)
        raise ValueError(msg)

    base_model = unwrap_model(model)
    track_names: list[str] = []
    if isinstance(base_model, BaseModel):
        track_names = base_model.track_names_for_species(species)  # validates the species
        if content_mask is not None and not base_model.consumes_content_mask:
            logger.warning(
                "%s does not consume a content mask, so it runs without content_mask. "
                "Its fill positions are still held fixed in the references and scored zero.",
                type(base_model).__name__,
            )
    elif content_mask is not None:
        logger.warning(
            "%s is not a BaseModel; content_mask cannot be forwarded to it. "
            "Its fill positions are still held fixed in the references and scored zero.",
            type(model).__name__,
        )
    _reject_rescale_rule_subclasses(base_model)
    _warn_about_unsupported_modules(base_model)

    concrete = concrete_base_mask(integer)  # (B, L), A/C/G/T
    fixed = ~concrete  # (B, L), N or padding: never shuffled or scored, restored for the model
    # The mask decides what is shuffled and scored for every model; only a BaseModel is handed it.
    scored = concrete if content_mask is None else scored_positions(integer, content_mask.detach().cpu())
    forwards_mask = content_mask is not None and isinstance(base_model, BaseModel)
    mask_rows = content_mask.detach().cpu().bool() if content_mask is not None and forwards_mask else None

    # References shuffle only scored positions, so N, padding and fill stay identical to the
    # input and contribute nothing to the convergence sum, as in the native methods.
    # tangermeme validates every column as one base, so N and padding travel as a
    # placeholder base and are restored by the wrapper from the sequence codes.
    if random_state is None:
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        logger.info("random_state=None was chosen, using seed %d.", seed)
    else:
        seed = random_state

    # A plain module receives tangermeme's own layout; a user's wrapper keeps its config, except
    # that construction-time disabling of checkpointing is off: the run below switches
    # checkpointing off for itself and restores it afterwards.
    has_fixed = bool(fixed.any())  # once: every chunk must match the wrapper's auxiliary-input signature
    extra_inputs = [name for name, used in ((CONTENT_MASK, mask_rows is not None), (SEQUENCE_CODES, has_fixed)) if used]
    wrapper_config = (
        DictConfig({**model.config, "disable_checkpointing": False})
        if isinstance(model, TangermemeWrapper)
        else DictConfig({"transpose_input": False, "disable_checkpointing": False})
    )
    wrapped_model = TangermemeWrapper(
        model, wrapper_config, species=species, sum_bins=True, sum_tracks=target is None, extra_inputs=extra_inputs
    )
    # tangermeme moves the model to `device` itself; doing it first runs the probes below there too.
    wrapped_model.to(device)
    probe = _tangermeme_rows(integer[:1], fixed[:1])  # (1, 4, L)
    probe_args = _chunk_args(mask_rows, integer, has_fixed, slice(0, 1))
    if target is not None and isinstance(base_model, BaseModel):
        _validate_target(base_model, target, species, track_names, wrapped_model, probe, probe_args)

    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
        mem_allocated = torch.cuda.memory_allocated() / 1e9
        mem_reserved = torch.cuda.memory_reserved() / 1e9
        logger.info(f"Pre-attribution GPU memory: {mem_allocated:.2f} GB allocated, {mem_reserved:.2f} GB reserved")

    chunk = sequences_per_chunk(batch_size, n_shuffles)
    n_chunks = -(-n_sequences // chunk)
    logger.info(
        f"Computing DeepLIFT/SHAP attributions: n_shuffles={n_shuffles}, target={target}, species={species}, "
        f"device={device}, scored positions={int(scored.sum())}/{scored.numel()}, "
        f"{n_sequences} sequence(s) in {n_chunks} chunk(s) of up to {chunk}"
    )

    attribution_chunks: list[torch.Tensor] = []
    residual_chunks: list[torch.Tensor] = []
    relative_residual_chunks: list[torch.Tensor] = []
    # Every module's mode is put back afterwards, whatever tangermeme sets on the model, and
    # tangermeme's per-module bookkeeping never reaches or outlives the caller's attributes.
    with (
        eval_mode(wrapped_model),
        tangermeme_state_isolated(wrapped_model),
        gradient_checkpointing_disabled(base_model),
        shared_modules_separated(base_model),
        repeated_calls_rejected(wrapped_model),  # after the separation, so the copies are counted
    ):
        for first in tqdm(range(0, n_sequences, chunk), desc="DeepLIFT/SHAP chunks", disable=n_chunks == 1):
            rows = slice(first, min(first + chunk, n_sequences))
            references = (
                torch.stack(
                    [
                        with_placeholder_bases(
                            make_baselines(
                                integer[b],
                                "dinucleotide_shuffle",
                                num_baselines=n_shuffles,
                                seed=seed + b,
                                scored=scored[b],
                            ),
                            fixed[b],
                        )
                        for b in range(rows.start, rows.stop)
                    ]
                )
                .permute(0, 1, 3, 2)
                .contiguous()
            )  # (chunk, R, 4, L)
            X_chunk = _tangermeme_rows(integer[rows], fixed[rows])  # (chunk, 4, L)
            args = tuple(_chunk_args(mask_rows, integer, has_fixed, rows)) or None

            attributions = _tangermeme_deep_lift_shap(
                model=wrapped_model,
                X=X_chunk,
                args=args,
                target=0 if target is None else target,
                references=references,
                n_shuffles=n_shuffles,
                batch_size=batch_size,
                random_state=random_state,
                device=device,
                verbose=n_chunks == 1,
            ).to(torch.float32)
            attributions[~scored[rows].unsqueeze(1).expand_as(attributions)] = 0.0
            attribution_chunks.append(attributions)

            if completeness != "off":
                gap, predicted_difference = completeness_gaps(
                    wrapped_model,
                    X_chunk,
                    references,
                    attributions,
                    target=0 if target is None else target,
                    args=args,
                    batch_size=batch_size,
                    device=device,
                )
                residual_chunks.append(floored_completeness_residuals(gap, predicted_difference))
                relative_residual_chunks.append(
                    relative_completeness_residuals(gap, predicted_difference, attributions)
                )

    attributions = torch.cat(attribution_chunks)  # (B, 4, L)
    if residual_chunks:
        _report_completeness(
            torch.cat(residual_chunks), torch.cat(relative_residual_chunks), completeness, completeness_tolerance
        )

    logger.info(f"Computed attributions with shape: {tuple(attributions.shape)}")
    return attributions


def sequences_per_chunk(batch_size: int, n_shuffles: int) -> int:
    """Sequences whose references are materialised together: ``ceil(batch_size / n_shuffles)``, at least 1.

    tangermeme batches sequence-reference pairs, so this many sequences fill at least one
    forward batch while the references held in host memory stay proportional to
    ``batch_size`` rather than to the number of sequences.
    """
    if batch_size < 1 or n_shuffles < 1:
        msg = f"batch_size and n_shuffles must be positive; got {batch_size} and {n_shuffles}"
        logger.error(msg)
        raise ValueError(msg)
    return max(1, -(-batch_size // n_shuffles))


def _tangermeme_rows(integer: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
    """Channels-first one-hot ``(B, 4, L)`` of ``integer`` with N and padding as the placeholder base."""
    return with_placeholder_bases(indices_to_onehot(integer), fixed).permute(0, 2, 1).contiguous()


def _chunk_args(
    mask_rows: torch.Tensor | None, integer: torch.Tensor, has_fixed: bool, rows: slice
) -> list[torch.Tensor]:
    """The wrapper's auxiliary inputs for ``rows``, in ``extra_inputs`` order: mask, then codes.

    ``has_fixed`` is whether any row of the whole batch holds N or padding; it is decided
    once because the wrapper's input signature is fixed for the run.
    """
    args: list[torch.Tensor] = []
    if mask_rows is not None:
        args.append(mask_rows[rows])
    if has_fixed:
        args.append(integer[rows])
    return args


def unsupported_nonlinear_modules(model: nn.Module) -> Counter[str]:
    """Count leaf modules of ``model`` that are neither linear nor covered by the rescale rule.

    Returns class names with their counts. Classes are matched exactly, because tangermeme
    looks its rules up by type; a subclass of a covered activation is counted here, and
    `deep_lift_shap()` rejects it (see `rescale_rule_subclasses()`). This
    cannot see nonlinearities applied as functions (``F.gelu``, ``torch.sigmoid``) rather
    than modules; the completeness residual is the check for those.
    """
    counts: Counter[str] = Counter()
    for module in model.modules():
        if next(module.children(), None) is not None:
            continue
        kind = type(module)
        if kind in RESCALE_RULE_MODULES or kind in LINEAR_LEAF_MODULES:
            continue
        counts[kind.__name__] += 1
    return counts


def rescale_rule_subclasses(model: nn.Module) -> dict[str, tuple[str, str]]:
    """Modules whose class is a strict subclass of a rescale-rule module, by name.

    Each entry is `(class name, covered parent's name)`. tangermeme registers its hooks with
    `isinstance`, so it hooks these modules, but it looks the rule up by exact type and
    raises `KeyError` in the backward pass.
    """
    hooked = tuple(RESCALE_RULE_MODULES)
    found: dict[str, tuple[str, str]] = {}
    for name, module in model.named_modules():
        kind = type(module)
        if isinstance(module, hooked) and kind not in RESCALE_RULE_MODULES:
            parent = next(base for base in kind.__mro__ if base in RESCALE_RULE_MODULES)
            found[name] = (kind.__name__, parent.__name__)
    return found


def _reject_rescale_rule_subclasses(model: nn.Module) -> None:
    found = rescale_rule_subclasses(model)
    if not found:
        return
    listed = ", ".join(f"{name} ({kind}, a subclass of {parent})" for name, (kind, parent) in found.items())
    msg = (
        f"tangermeme will fail on this model: {listed}. It hooks subclasses of its DeepLIFT rescale-rule "
        "modules but only has a rule for the exact class, so the backward pass raises KeyError. "
        "Use the parent class itself for these modules."
    )
    logger.error(msg)
    raise ValueError(msg)


def _warn_about_unsupported_modules(model: nn.Module) -> None:
    counts = unsupported_nonlinear_modules(model)
    if not counts:
        return
    listed = ", ".join(f"{name} x{count}" for name, count in sorted(counts.items()))
    logger.warning(
        "DeepLIFT rescale rule does not cover these leaf modules; attributions through them are "
        "plain gradients and completeness may fail: %s. Check the reported completeness residuals.",
        listed,
    )


#: Instance attributes tangermeme 1.0.4 writes on every module of the model it explains: its
#: hook handles (set on hooked modules, removed from any module that has them) and its rule table.
TANGERMEME_MODULE_ATTRIBUTES: tuple[str, ...] = ("handles", "_NON_LINEAR_OPS")
#: Instance attributes tangermeme 1.0.4 writes only on the modules it hooks: the saved input
#: and output of the last forward pass.
TANGERMEME_ACTIVATION_ATTRIBUTES: tuple[str, ...] = ("input", "output")


def _tangermeme_attributes(module: nn.Module) -> tuple[str, ...]:
    """Names tangermeme may write on ``module``; the activation names only where it hooks."""
    if isinstance(module, tuple(RESCALE_RULE_MODULES)):
        return TANGERMEME_MODULE_ATTRIBUTES + TANGERMEME_ACTIVATION_ATTRIBUTES
    return TANGERMEME_MODULE_ATTRIBUTES


@contextmanager
def tangermeme_state_isolated(model: nn.Module) -> Iterator[None]:
    """Keep tangermeme's per-module bookkeeping apart from the caller's for the block.

    tangermeme stores its hook handles in ``module.handles`` and, when it finishes or fails,
    removes every handle it finds under that name on any module, then deletes the attribute.
    A caller that keeps its own handles there loses its hooks. tangermeme also leaves the
    saved ``input`` and ``output`` tensors on every module it hooked.

    While the block runs, attributes of the names tangermeme uses on a module are taken off
    it, so tangermeme only ever sees its own. ``input`` and ``output`` are taken only from
    the rescale-rule modules tangermeme hooks: on any other module they stay in place, so a
    model whose forward pass reads them keeps working. Afterwards, also on error, any
    tangermeme hook still registered is removed, its attributes are deleted, so no saved
    activation outlives the call, and the caller's attributes are put back as they were.
    """
    held: list[tuple[nn.Module, dict[str, object]]] = []
    for module in model.modules():
        attributes = vars(module)
        taken = {name: attributes.pop(name) for name in _tangermeme_attributes(module) if name in attributes}
        if taken:
            held.append((module, taken))
    try:
        yield
    finally:
        for module in model.modules():
            attributes = vars(module)
            for handle in attributes.get("handles", ()):
                handle.remove()
            for name in _tangermeme_attributes(module):
                attributes.pop(name, None)
        for module, taken in held:
            vars(module).update(taken)


@contextmanager
def shared_modules_separated(model: nn.Module) -> Iterator[None]:
    """Give every extra registration of a shared rescale-rule module its own copy for the block.

    tangermeme keeps one activation pair per module, so a module registered in several places
    and run more than once per forward pass, such as the single ``MaxPool1d`` borzoi-pytorch
    puts in ``res_tower``, ``unet1`` and the trunk, has its earlier activations overwritten and
    the backward pass fails on mismatched shapes. While the block runs, each duplicate slot
    holds a deep copy of the module; the copies carry no parameters or buffers, so the forward
    pass is unchanged. The originals are put back afterwards, also on error, so the caller's
    module graph is as it was. Modules with parameters or buffers are left alone, because
    copying them would untie shared weights.
    """
    first_seen: set[int] = set()
    swapped: list[tuple[nn.Module, str, nn.Module]] = []
    names: list[str] = []
    for name, module in model.named_modules(remove_duplicate=False):
        if id(module) not in first_seen:
            first_seen.add(id(module))
            continue
        stateless = next(module.parameters(), None) is None and next(module.buffers(), None) is None
        if type(module) not in RESCALE_RULE_MODULES or not stateless:
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        swapped.append((parent, attr, module))
        names.append(name)
        setattr(parent, attr, copy.deepcopy(module))
    if names:
        logger.info("Separated shared module registrations for attribution: %s", ", ".join(names))
    try:
        yield
    finally:
        for parent, attr, module in reversed(swapped):
            setattr(parent, attr, module)


@contextmanager
def repeated_calls_rejected(wrapped_model: TangermemeWrapper) -> Iterator[None]:
    """Raise as soon as a rescale-rule module runs a second time in one forward pass of the block.

    tangermeme saves one input and one output per hooked module, so a later call overwrites
    the activations the backward pass needs for an earlier one: the scores are silently wrong
    when the shapes agree and the backward pass fails when they do not. Whether a module is
    reused can depend on the input, for example on the batch size, so the calls are counted
    in every forward pass of ``wrapped_model`` made inside the block, the ones tangermeme
    scores included, not in a probe. The second call raises ``ValueError`` before the module
    runs, so no backward pass and no score follows it. The counting hooks are removed
    afterwards, also on error.
    """
    hooked = tuple(RESCALE_RULE_MODULES)
    called: set[str] = set()

    def start_forward(_module: nn.Module, _inputs: object) -> None:
        called.clear()

    def count_call(name: str) -> None:
        if name not in called:
            called.add(name)
            return
        msg = (
            f"DeepLIFT/SHAP cannot score this model: {name.removeprefix('model.')} ran a second time in one "
            "forward pass, and tangermeme keeps one activation pair per module, so the scores would be wrong. "
            "Give each call its own module instance, for example one nn.ReLU() per use."
        )
        logger.error(msg)
        raise ValueError(msg)

    handles = [wrapped_model.register_forward_pre_hook(start_forward)]
    handles.extend(
        module.register_forward_pre_hook(lambda _module, _inputs, name=name: count_call(name))
        for name, module in wrapped_model.named_modules()
        if isinstance(module, hooked)
    )
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _probe_forward(
    wrapped_model: TangermemeWrapper, probe_input: torch.Tensor, probe_args: list[torch.Tensor]
) -> torch.Tensor:
    """One gradient-free forward of the first row through the wrapper, as tangermeme runs the model.

    On the model's device, in its dtype and in evaluation mode; ``eval_mode`` puts every
    module's mode back, so a partially frozen model keeps its layout.
    """
    param = next(wrapped_model.parameters(), None)
    device, dtype = (probe_input.device, probe_input.dtype) if param is None else (param.device, param.dtype)
    with torch.no_grad(), eval_mode(wrapped_model):
        return wrapped_model(
            probe_input.to(device=device, dtype=dtype), *(arg[:1].to(device=device, dtype=dtype) for arg in probe_args)
        )


def completeness_gaps(
    wrapped_model: TangermemeWrapper,
    X: torch.Tensor,
    references: torch.Tensor,
    attributions: torch.Tensor,
    *,
    target: int,
    args: tuple[torch.Tensor, ...] | None,
    batch_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sequence completeness gap and the prediction difference it is measured against.

    DeepLIFT promises that the attributions of a sequence sum to the difference between its
    prediction and the mean prediction over its references. Returns ``(gap, difference)``,
    both ``(B,)`` float32 on the CPU: ``difference`` is that prediction difference and
    ``gap`` is how far, in absolute terms, the attributions sum from it. ``X`` and
    ``references`` are what tangermeme was given, ``(B, 4, L)`` and ``(B, R, 4, L)``;
    ``args`` are the same per-row auxiliary inputs.
    """
    n_sequences, n_references = references.shape[:2]
    all_rows = torch.cat([X, references.flatten(0, 1)])  # (B + B*R, 4, L)
    all_args = None
    if args is not None:
        all_args = tuple(torch.cat([arg, arg.repeat_interleave(n_references, dim=0)]) for arg in args)
    with torch.no_grad():
        outputs = _tangermeme_predict(wrapped_model, all_rows, args=all_args, batch_size=batch_size, device=device)
    outputs = outputs[:, target].to(torch.float32)  # (B + B*R,)
    predicted_difference = outputs[:n_sequences] - outputs[n_sequences:].view(n_sequences, n_references).mean(dim=1)
    explained = attributions.to(torch.float32).sum(dim=(1, 2))
    return (explained - predicted_difference).abs(), predicted_difference


def floored_completeness_residuals(gap: torch.Tensor, predicted_difference: torch.Tensor) -> torch.Tensor:
    """Completeness gap ``(B,)`` divided by the prediction difference, floored at :data:`COMPLETENESS_DIFFERENCE_FLOOR`.

    A relative error for prediction differences above the floor and the absolute gap below
    it. This is the residual ``completeness="strict"`` tests; see the floor's documentation
    for what it cannot detect.
    """
    return gap / predicted_difference.abs().clamp(min=COMPLETENESS_DIFFERENCE_FLOOR)


def relative_completeness_residuals(
    gap: torch.Tensor, predicted_difference: torch.Tensor, attributions: torch.Tensor
) -> torch.Tensor:
    """Completeness gap ``(B,)`` as a fraction of the size of the attributions ``(B, 4, L)``.

    The gap is divided by the summed absolute attribution of the sequence, or by the absolute
    prediction difference where that is larger. Multiplying the model's output by a constant
    multiplies the gap and both of these by it, so the result does not depend on the output
    scale: 0 is complete, and values near or above 1 mean the attributions miss about as
    much as they explain.

    The summed absolute attribution is used rather than the prediction difference alone
    because the difference is often a small remainder of large positive and negative
    attributions; dividing by it would report rounding error as incompleteness. A sequence
    with no gap is 0 also when it has no attribution at all. A gap that is not finite, from a
    NaN or infinite prediction or attribution, stays non-finite rather than reading as complete.
    """
    size = torch.maximum(attributions.to(torch.float32).abs().sum(dim=(1, 2)), predicted_difference.abs())
    return torch.where(gap == 0, torch.zeros_like(gap), gap / size.clamp(min=torch.finfo(torch.float32).tiny))


def completeness_residuals(
    wrapped_model: TangermemeWrapper,
    X: torch.Tensor,
    references: torch.Tensor,
    attributions: torch.Tensor,
    *,
    target: int,
    args: tuple[torch.Tensor, ...] | None,
    batch_size: int,
    device: str,
) -> torch.Tensor:
    """Per-sequence floored completeness residual of DeepLIFT attributions, ``(B,)`` on the CPU.

    :func:`completeness_gaps` followed by :func:`floored_completeness_residuals`: the absolute
    gap, divided by the prediction difference floored at 1, so it reads as a relative error
    for large outputs and an absolute one near zero.
    """
    gap, predicted_difference = completeness_gaps(
        wrapped_model, X, references, attributions, target=target, args=args, batch_size=batch_size, device=device
    )
    return floored_completeness_residuals(gap, predicted_difference)


def _report_completeness(
    residuals: torch.Tensor, relative: torch.Tensor, completeness: Completeness, tolerance: float
) -> None:
    """Log the floored residuals ``(B,)``; raise on them when strict; warn when only the floor let them pass.

    ``relative`` ``(B,)`` are the same gaps from :func:`relative_completeness_residuals`.

    A residual that is not finite means a prediction or an attribution was NaN or infinite, so
    the scores of that sequence are unusable: strict raises and report warns, and the finite
    residuals above the tolerance are counted in the same message. Comparisons with NaN are
    False, so this is tested before the maximum is taken.
    """
    finite = torch.isfinite(residuals) & torch.isfinite(relative)
    if not bool(finite.all()):
        affected = torch.nonzero(~finite).flatten().tolist()
        shown = ", ".join(str(b) for b in affected[:_NON_FINITE_INDICES_SHOWN])
        if len(affected) > _NON_FINITE_INDICES_SHOWN:
            shown = f"{shown}, ..."
        message = (
            f"Completeness residuals are not finite for {len(affected)} of {residuals.numel()} sequence(s) "
            f"(batch index {shown}): the model's prediction for the sequence or one of its references, or the "
            "attributions, contain NaN or infinity, so the scores of these sequences are unusable. Check the "
            "model output on these sequences and their shuffled references (for example a logarithm or division "
            "of a non-positive value, or overflow in reduced precision), then rerun."
        )
        n_finite = int(finite.sum())
        if n_finite:
            finite_residuals = residuals[finite]
            over = int((finite_residuals > tolerance).sum())
            message = (
                f"{message} Of the {n_finite} finite residual(s): max {float(finite_residuals.max()):.2e}, "
                f"mean {float(finite_residuals.mean()):.2e} (tolerance {tolerance:.0e}); "
                f"{over} sequence(s) exceed the tolerance"
            )
            if over:
                message = (
                    f"{message}, so some operation in the model also has no DeepLIFT rescale rule "
                    "(see the module warning above, or a functional nonlinearity)"
                )
            message = f"{message}."
        if completeness == "strict":
            logger.error(message)
            raise ValueError(message)
        logger.warning(message)
        return
    worst = float(residuals.max())
    message = (
        f"Completeness residuals over {residuals.numel()} sequence(s): max {worst:.2e}, "
        f"mean {float(residuals.mean()):.2e} (tolerance {tolerance:.0e}); "
        f"relative to the size of the attributions: max {float(relative.max()):.2e}"
    )
    if worst > tolerance:
        over = int((residuals > tolerance).sum())
        message = (
            f"{message}; {over} sequence(s) exceed the tolerance. Some operation in the model has no DeepLIFT "
            "rescale rule (see the module warning above, or a functional nonlinearity), so these "
            "attributions are not exact DeepLIFT scores."
        )
        if completeness == "strict":
            logger.error(message)
            raise ValueError(message)
        logger.warning(message)
        return
    hidden = int((relative > tolerance).sum())
    if hidden == 0:
        logger.info(message)
        return
    # The floored residual passed only because the prediction differences are below the floor,
    # where it is an absolute gap that shrinks with the output scale (see COMPLETENESS_DIFFERENCE_FLOOR).
    logger.warning(
        f"{message}. The residuals are within the tolerance, but for {hidden} sequence(s) the gap exceeds "
        f"{tolerance:.0e} of the attributions themselves. Prediction differences below "
        f"{COMPLETENESS_DIFFERENCE_FLOOR:g} are compared as absolute gaps, which a small output scale keeps "
        "small, so the check cannot tell whether these attributions are complete. Some operation in the model "
        "may have no DeepLIFT rescale rule (see the module warning above, or a functional nonlinearity)."
    )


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
    out = _probe_forward(wrapped_model, probe_input, probe_args)
    if out.dim() != 2:
        msg = f"Expected the wrapped model to reduce to (1, C); got {tuple(out.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    track_helpers.validate_track_indices([target], out.shape[-1])
