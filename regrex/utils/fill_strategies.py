"""Configurable, reproducible sequence-fill strategies for inference on short designs.

When a design sequence is shorter than a model's ``input_length`` it must be filled
out to the full window before the model can run.  *How* the flanking context is filled
changes what the model sees, so this module exposes a small **registry** of fill
strategies (mirroring ``regrex.evaluation.metrics_registry``) that a user can select by
name and parameterise via Hydra:

- ``pad_token`` — uniform :data:`~regrex.utils.sequence_encoding.ONEHOT_PAD` (``[0.25]*4``).
- ``N`` — :data:`~regrex.utils.sequence_encoding.ONEHOT_N` (``[0, 0, 0, 0]``, no signal).
- ``random`` — i.i.d. uniform A/C/G/T one-hot (seeded).
- ``dinucleotide_shuffle`` — composition-matched control derived by dinucleotide-shuffling
  the design (:func:`regrex.utils.sequence_shuffle.dinucleotide_shuffle`).
- ``genomic`` — real endogenous flanks fetched from a FASTA, per-sequence: each design
  is extended with the up/downstream genome at its own ``(chrom, start, end)`` locus.
- ``quiet_locus`` — flanks sampled from a user-supplied silent/background region.

The single entry point is :func:`fill_design_to_length`, which places the design within
the window (``center`` default; ``left``/``right`` optional), applies the chosen strategy
to the flanks, and returns both the filled one-hot sequence and a bp-resolution
``content_mask`` (polarity from :mod:`regrex.utils.sequence_encoding`: ``True`` = real
insert/content, ``False`` = fill).

Fill flanks are constants with respect to the design, so the differentiable design path
(``forward_onehot`` used by Ledidi) keeps gradient flow through the insert region.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from pyfaidx import Fasta

from regrex.utils.crop_geometry import output_bins_covering_span
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import (
    CONTENT_MASK_FILL,
    NUM_BASES,
    ONEHOT_N,
    ONEHOT_PAD,
    indices_to_onehot,
    one_hot_to_indices,
    seq_to_indices,
    to_one_hot,
)
from regrex.utils.sequence_shuffle import dinucleotide_shuffle
from regrex.utils.sequence_utils import calculate_padding, genomic_flank_onehot

logger = setup_logger(__name__)

# Insert placement within the model window.
PLACEMENT_CENTER = "center"
PLACEMENT_LEFT = "left"
PLACEMENT_RIGHT = "right"
VALID_PLACEMENTS = (PLACEMENT_CENTER, PLACEMENT_LEFT, PLACEMENT_RIGHT)


@dataclass
class FillConfig:
    """User-selectable, reproducible sequence-fill configuration.

    This is the Hydra ``_target_`` for ``conf/fill/*.yaml``.

    Args:
        strategy: Fill-strategy name; must be a key of :data:`FILL_STRATEGIES`.
        placement: Where to place the insert in the window
            (``'center'``/``'left'``/``'right'``).
        seed: Seed for stochastic strategies (``random``, ``dinucleotide_shuffle``,
            and seeded ``quiet_locus`` sampling). ``None`` is non-reproducible and warns.
        include_fill_in_signal: Whether the extracted model output includes fill
            positions. For binned models, ``None`` (default) and ``False`` select the
            insert's bins and ``True`` keeps every output bin; the ``reduce`` argument
            of :meth:`~regrex.models.base.BaseModel.predict_on_design` decides whether
            the selected bins are aggregated. For scalar models, see that method.
        resample_each_call: In generation, whether to rebuild context on every oracle
            call. ``False`` keeps one context fixed within a design run so prediction
            changes reflect insert edits. One-shot inference is always stateless.
        strategy_kwargs: Per-strategy keyword arguments. For ``genomic`` (per-sequence):
            ``genome`` plus ``chrom``/``start``/``end`` (and optional ``chrom_length``) as
            scalars or per-item lists of length ``B``. For ``quiet_locus``: ``genome``,
            ``chrom``, ``start`` (and optional ``end`` for seeded offset sampling).
    """

    strategy: str = "random"
    placement: str = PLACEMENT_CENTER
    seed: int | None = None
    include_fill_in_signal: bool | None = None
    resample_each_call: bool = False
    strategy_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PlacementGeometry:
    """Shared input-placement geometry for filling and output extraction."""

    target_length: int
    bin_size: int
    adjusted_design_length: int
    left_pad: int
    right_pad: int
    inner_left: int
    inner_right: int

    @property
    def insert_start(self) -> int:
        """Base-pair offset where the original insert starts."""
        return self.left_pad + self.inner_left

    @property
    def design_bins(self) -> int:
        """Number of complete output bins covering the adjusted insert region."""
        return self.adjusted_design_length // self.bin_size

    @property
    def adjusted_insert_end(self) -> int:
        """Base-pair offset (exclusive) where the bin-aligned insert region ends."""
        return self.left_pad + self.adjusted_design_length

    def output_bin_slice(self, output_bins: int, placement: str) -> tuple[int, int]:
        """Return the output-bin interval covering the adjusted insert region.

        The interval is translated from the recorded insert position (``left_pad``) through the
        model's bin-grid centre crop (:func:`~regrex.utils.crop_geometry.output_bins_covering_span`),
        not re-centred in the output: for a 256 bp insert centred in a 2048 bp / 128 bp / 7-bin
        model the insert sits at input bins ``[7, 9)`` and the output keeps bins ``[4, 11)``, so the
        insert maps to output bins ``[3, 5)``. The interval is not clipped; the caller validates
        it against ``output_bins``.
        """
        if placement != PLACEMENT_CENTER and output_bins * self.bin_size != self.target_length:
            msg = (
                f"placement='{placement}' requires the model output to span the full input "
                f"(output_bins*bin_size == input_length); "
                f"{output_bins}*{self.bin_size} != {self.target_length}. "
                "Use placement='center' for this model."
            )
            logger.error(msg)
            raise ValueError(msg)
        return output_bins_covering_span(
            self.left_pad, self.adjusted_insert_end, self.bin_size, self.target_length, output_bins
        )


@dataclass
class FillContext:
    """Inputs handed to a fill strategy for one call."""

    # (B, L_design, 4) detached design; positions outside ``source_mask`` hold ONEHOT_PAD.
    # Soft rows are not hardened here: read it with ``one_hot_to_indices``, which keeps
    # canonical N and padding rows and takes the argmax of every other row.
    source: torch.Tensor
    n_left: int
    n_right: int
    device: torch.device
    dtype: torch.dtype
    generator: torch.Generator  # CPU generator, seeded
    seed: int | None
    strategy_kwargs: dict[str, Any]

    @property
    def batch_size(self) -> int:
        return self.source.shape[0]


# A fill strategy returns channels-last one-hot flanks (left, right),
# shapes (B, n_left, 4) and (B, n_right, 4).
FillStrategy = Callable[[FillContext], tuple[torch.Tensor, torch.Tensor]]


def _empty_flank(batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros(batch_size, 0, NUM_BASES, device=device, dtype=dtype)


def _constant_flank(vec: list[float], n: int, ctx: FillContext) -> torch.Tensor:
    if n <= 0:
        return _empty_flank(ctx.batch_size, ctx.device, ctx.dtype)
    base = torch.tensor(vec, device=ctx.device, dtype=ctx.dtype)
    return base.view(1, 1, NUM_BASES).expand(ctx.batch_size, n, NUM_BASES).contiguous()


def _fill_pad_token(ctx: FillContext) -> tuple[torch.Tensor, torch.Tensor]:
    return _constant_flank(ONEHOT_PAD, ctx.n_left, ctx), _constant_flank(ONEHOT_PAD, ctx.n_right, ctx)


def _fill_n(ctx: FillContext) -> tuple[torch.Tensor, torch.Tensor]:
    return _constant_flank(ONEHOT_N, ctx.n_left, ctx), _constant_flank(ONEHOT_N, ctx.n_right, ctx)


def _fill_random(ctx: FillContext) -> tuple[torch.Tensor, torch.Tensor]:
    def draw(n: int) -> torch.Tensor:
        if n <= 0:
            return _empty_flank(ctx.batch_size, ctx.device, ctx.dtype)
        idx = torch.randint(0, NUM_BASES, (ctx.batch_size, n), generator=ctx.generator)  # CPU
        return F.one_hot(idx, num_classes=NUM_BASES).to(device=ctx.device, dtype=ctx.dtype)

    return draw(ctx.n_left), draw(ctx.n_right)


def _fill_dinucleotide_shuffle(ctx: FillContext) -> tuple[torch.Tensor, torch.Tensor]:
    """Composition-matched flanks via dinucleotide shuffling of the design.

    ``ceil(total / L)`` independent shuffles of the design
    (:func:`~regrex.utils.sequence_shuffle.dinucleotide_shuffle`) are concatenated in order,
    truncated to ``total`` and split into the left and right flanks. Each full ``L`` block
    keeps the design's dinucleotide counts and end bases; truncation, the flank split and
    the joins between copies do not preserve whole-flank pair counts. N, padding and
    positions outside ``source_mask`` (copied as padding) stay at their offsets in every
    copy, and each run of bases between them is shuffled on its own.
    """
    total = ctx.n_left + ctx.n_right
    if total == 0:
        empty = _empty_flank(ctx.batch_size, ctx.device, ctx.dtype)
        return empty, empty

    design_len = ctx.source.shape[1]
    if design_len < 2:
        msg = f"dinucleotide_shuffle fill needs a design of length >= 2, got {design_len}."
        logger.error(msg)
        raise ValueError(msg)

    n_copies = math.ceil(total / design_len)
    # FillConfig.seed=None reseeded ctx.generator from entropy; draw the shuffle seed from it.
    seed = ctx.seed if ctx.seed is not None else int(torch.randint(0, 2**32, (1,), generator=ctx.generator))
    indices = torch.from_numpy(one_hot_to_indices(ctx.source))  # (B, L) on CPU
    shuffled = dinucleotide_shuffle(indices, n_copies, seed=seed)  # (B, n_copies, L)
    stream = shuffled.reshape(ctx.batch_size, n_copies * design_len)[:, :total]
    stream = indices_to_onehot(stream.to(ctx.device)).to(ctx.dtype)  # (B, total, 4)
    return stream[:, : ctx.n_left], stream[:, ctx.n_left :]


def _resolve_genome(genome: Fasta | str | Path) -> Fasta:
    if isinstance(genome, Fasta):
        return genome
    if isinstance(genome, (str, Path)):
        return Fasta(str(genome))
    msg = f"genome must be a pyfaidx.Fasta or a path, got {type(genome).__name__}."
    logger.error(msg)
    raise ValueError(msg)


def _require_kwargs(strategy_kwargs: dict[str, Any], keys: tuple[str, ...], strategy: str) -> None:
    missing = [k for k in keys if strategy_kwargs.get(k) is None]
    if missing:
        msg = f"Fill strategy '{strategy}' requires strategy_kwargs {list(keys)}; missing {missing}."
        logger.error(msg)
        raise ValueError(msg)


def _flank_from_numpy(flank_np: np.ndarray, ctx: FillContext) -> torch.Tensor:
    return torch.from_numpy(flank_np).unsqueeze(0).expand(ctx.batch_size, -1, -1).to(device=ctx.device, dtype=ctx.dtype)


def _as_per_item(value: Any, batch_size: int, name: str) -> list[Any]:
    """Normalise a genomic coordinate to a per-item list of length ``batch_size``.

    Genomic fill is endogenous and therefore per-sequence: each design carries its own
    locus. A scalar is broadcast to the whole batch; a list/tuple must match the batch.
    """
    if isinstance(value, (list, tuple)):
        if len(value) != batch_size:
            msg = f"genomic fill: '{name}' has {len(value)} entries but the batch has {batch_size} sequences."
            logger.error(msg)
            raise ValueError(msg)
        return list(value)
    return [value] * batch_size


def _fill_genomic(ctx: FillContext) -> tuple[torch.Tensor, torch.Tensor]:
    """Extend each design with its own endogenous genomic flanks.

    Genomic fill is per-sequence: every design has its own ``(chrom, start, end)`` locus.
    The left flank is the genome immediately upstream of ``start`` and the right flank the
    genome immediately downstream of ``end``; the design is placed between them so the
    window reconstructs the real contiguous locus. ``end - start`` must therefore equal the
    design length — a mismatch would splice a differently-sized interval (an indel, which
    needs explicit semantics and is out of scope). Coordinates may be scalars (broadcast
    across the batch) or per-item lists of length ``B``.
    """
    kw = ctx.strategy_kwargs
    _require_kwargs(kw, ("genome", "chrom", "start", "end"), "genomic")
    genome = _resolve_genome(kw["genome"])
    batch_size = ctx.batch_size
    chroms = _as_per_item(kw["chrom"], batch_size, "chrom")
    starts = _as_per_item(kw["start"], batch_size, "start")
    ends = _as_per_item(kw["end"], batch_size, "end")
    chrom_lengths = _as_per_item(kw.get("chrom_length"), batch_size, "chrom_length")

    left_items, right_items = [], []
    for i in range(batch_size):
        start_i, end_i, clen_i = int(starts[i]), int(ends[i]), chrom_lengths[i]
        # Left flank is fetched upstream of start, right flank downstream of end, so a
        # negative or reversed interval yields nonsense slices — guard only that.
        if start_i < 0 or end_i < start_i:
            msg = f"genomic fill: invalid interval {chroms[i]}:{start_i}-{end_i} for item {i}."
            logger.error(msg)
            raise ValueError(msg)
        design_length = ctx.source.shape[1]
        if end_i - start_i != design_length:
            msg = (
                f"genomic fill: interval length {end_i - start_i} does not match design length "
                f"{design_length} for item {i}. Length-changing replacements are not supported."
            )
            logger.error(msg)
            raise ValueError(msg)
        # Match legacy pad_sequence(genomic): 'N' when the design spans the whole
        # chromosome (so any flank is off-contig), otherwise '.' at contig ends.
        pad_char = "N" if (clen_i is not None and start_i == 0 and end_i == clen_i) else "."
        left_items.append(
            torch.from_numpy(genomic_flank_onehot(genome, chroms[i], start_i, ctx.n_left, "left", clen_i, pad_char))
        )
        right_items.append(
            torch.from_numpy(genomic_flank_onehot(genome, chroms[i], end_i, ctx.n_right, "right", clen_i, pad_char))
        )
    left = torch.stack(left_items).to(device=ctx.device, dtype=ctx.dtype)  # (B, n_left, 4)
    right = torch.stack(right_items).to(device=ctx.device, dtype=ctx.dtype)  # (B, n_right, 4)
    return left, right


def _fill_quiet_locus(ctx: FillContext) -> tuple[torch.Tensor, torch.Tensor]:
    kw = ctx.strategy_kwargs
    _require_kwargs(kw, ("genome", "chrom", "start"), "quiet_locus")
    genome = _resolve_genome(kw["genome"])
    chrom, start = kw["chrom"], int(kw["start"])
    total = ctx.n_left + ctx.n_right
    if total == 0:
        empty = _empty_flank(ctx.batch_size, ctx.device, ctx.dtype)
        return empty, empty

    region_end = kw.get("end")
    offset = 0
    if region_end is not None:
        # `end` is the declared region boundary: the fill must fit within [start, end),
        # and any sampled offset must keep the block inside it.
        span = int(region_end) - start - total
        if span < 0:
            msg = (
                f"quiet_locus region {chrom}:{start}-{region_end} supplies "
                f"{int(region_end) - start} bp but {total} bp of fill are required."
            )
            logger.error(msg)
            raise ValueError(msg)
        if ctx.seed is not None and span > 0:
            offset = int(torch.randint(0, span + 1, (1,), generator=ctx.generator).item())
            logger.info(f"quiet_locus: sampled offset {offset} within region (seed={ctx.seed}).")

    block_start = start + offset
    block_seq = str(genome[chrom][block_start : block_start + total].seq)
    if len(block_seq) < total:
        msg = (
            f"quiet_locus region {chrom}:{block_start} supplies {len(block_seq)} bp but "
            f"{total} bp of fill are required. Provide a longer background region."
        )
        logger.error(msg)
        raise ValueError(msg)

    block = _flank_from_numpy(to_one_hot(seq_to_indices(block_seq)), ctx)  # (B, total, 4)
    return block[:, : ctx.n_left], block[:, ctx.n_left :]


FILL_STRATEGIES: dict[str, FillStrategy] = {
    "pad_token": _fill_pad_token,
    "N": _fill_n,
    "random": _fill_random,
    "dinucleotide_shuffle": _fill_dinucleotide_shuffle,
    "genomic": _fill_genomic,
    "quiet_locus": _fill_quiet_locus,
}

_STOCHASTIC_STRATEGIES = frozenset({"random", "dinucleotide_shuffle"})


def compute_placement_geometry(
    design_length: int, target_length: int, bin_size: int, placement: str
) -> PlacementGeometry:
    """Compute shared input placement and output extraction geometry.

    Reuses :func:`~regrex.utils.sequence_utils.calculate_padding` for the ceil-to-bin
    adjustment, total-pad computation, and the "design exceeds window" guard, then splits
    the total pad according to ``placement``.  ``target_length`` and the adjusted design
    length are both multiples of ``bin_size``, so the ``left``/``right`` splits stay
    bin-aligned (the insert starts on a bin boundary), keeping bin extraction well defined.
    """
    adjusted, left_pad, right_pad = calculate_padding(design_length, target_length, bin_size, align_to_bins=True)
    total_pad = left_pad + right_pad
    if placement == PLACEMENT_LEFT:
        left_pad, right_pad = 0, total_pad
    elif placement == PLACEMENT_RIGHT:
        left_pad, right_pad = total_pad, 0
    elif placement != PLACEMENT_CENTER:
        msg = f"Unknown placement '{placement}'. Valid: {VALID_PLACEMENTS}."
        logger.error(msg)
        raise ValueError(msg)

    inner_gap = adjusted - design_length
    if placement == PLACEMENT_LEFT:
        inner_left, inner_right = 0, inner_gap
    elif placement == PLACEMENT_RIGHT:
        inner_left, inner_right = inner_gap, 0
    else:
        inner_left = inner_gap // 2
        inner_right = inner_gap - inner_left

    return PlacementGeometry(
        target_length=target_length,
        bin_size=bin_size,
        adjusted_design_length=adjusted,
        left_pad=left_pad,
        right_pad=right_pad,
        inner_left=inner_left,
        inner_right=inner_right,
    )


def compute_placement_pads(
    design_length: int, target_length: int, bin_size: int, placement: str
) -> tuple[int, int, int]:
    """Return ``(adjusted_design_length, left_pad, right_pad)`` for compatibility."""
    geometry = compute_placement_geometry(design_length, target_length, bin_size, placement)
    return geometry.adjusted_design_length, geometry.left_pad, geometry.right_pad


def fill_design_to_length(
    design: torch.Tensor,
    target_length: int,
    bin_size: int,
    config: FillConfig,
    fill_template: torch.Tensor | None = None,
    source_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill a short design out to ``target_length`` using the configured strategy.

    Tensor-shape contract (B=batch, L=length, C=4 channels):

    - ``design``: channels-last one-hot ``(B, L_design, 4)``. May carry gradient
      (the differentiable design path); the returned tensor preserves it through the
      insert region while flanks are constants.
    - returns ``(padded, content_mask)`` where ``padded`` is ``(B, target_length, 4)``
      and ``content_mask`` is ``(B, target_length)`` bool with ``True`` at insert
      positions and ``False`` at fill positions (polarity per
      :mod:`regrex.utils.sequence_encoding`).

    A sub-bin inner gap (present only when ``L_design`` is not a multiple of ``bin_size``)
    is filled with ``N`` regardless of strategy — it is a ``< bin_size`` alignment artifact,
    not experimental context, and is marked as fill in ``content_mask``.

    Args:
        design: Channels-last one-hot design ``(B, L_design, 4)``.
        target_length: Full model window length in bp (must be a multiple of ``bin_size``).
        bin_size: Model output bin size in bp.
        config: Fill configuration (strategy, placement, seed, kwargs).
        source_mask: Optional authoritative bool mask (1|B, L_design). False insert
            positions remain excluded even if their encoding contains ordinary bases.
        fill_template: Optional pre-materialized ``(1|B, target_length, 4)`` context.
            The current insert replaces the template's insert positions while its
            flanks remain fixed. Used by generation oracles, not one-shot inference.

    Raises:
        ValueError: On unknown strategy/placement, a design longer than the window, or
            missing strategy kwargs.
    """
    if design.dim() != 3 or design.shape[-1] != NUM_BASES:
        msg = f"design must be channels-last one-hot (B, L, {NUM_BASES}); got shape {tuple(design.shape)}."
        logger.error(msg)
        raise ValueError(msg)

    if config.strategy not in FILL_STRATEGIES:
        msg = f"Unknown fill strategy '{config.strategy}'. Valid: {sorted(FILL_STRATEGIES)}."
        logger.error(msg)
        raise ValueError(msg)

    batch_size, design_length, _ = design.shape
    device, dtype = design.device, design.dtype
    if source_mask is None:
        source_mask = torch.ones((batch_size, design_length), dtype=torch.bool, device=device)
    elif (
        source_mask.dtype != torch.bool
        or source_mask.ndim != 2
        or source_mask.shape[1] != design_length
        or source_mask.shape[0] not in (1, batch_size)
    ):
        raise ValueError(
            f"source_mask must be bool (1|{batch_size}, {design_length}), got {source_mask.shape} / {source_mask.dtype}."
        )
    else:
        source_mask = source_mask.to(device=device).expand(batch_size, -1)

    geometry = compute_placement_geometry(design_length, target_length, bin_size, config.placement)
    left_pad, right_pad = geometry.left_pad, geometry.right_pad
    inner_left, inner_right = geometry.inner_left, geometry.inner_right
    inner_gap = inner_left + inner_right

    if fill_template is not None:
        if (
            fill_template.dim() != 3
            or fill_template.shape[1:] != (target_length, NUM_BASES)
            or fill_template.shape[0] not in (1, batch_size)
        ):
            msg = (
                f"fill_template must have shape (1|{batch_size}, {target_length}, {NUM_BASES}); "
                f"got {tuple(fill_template.shape)}."
            )
            logger.error(msg)
            raise ValueError(msg)
        template = fill_template.to(device=device, dtype=dtype)
        if template.shape[0] == 1 and batch_size > 1:
            template = template.expand(batch_size, -1, -1)
        insert_start = geometry.insert_start
        padded = torch.cat([template[:, :insert_start], design, template[:, insert_start + design_length :]], dim=1)
        content_mask = torch.full((batch_size, target_length), CONTENT_MASK_FILL, dtype=torch.bool, device=device)
        content_mask[:, insert_start : insert_start + design_length] = source_mask
        return padded, content_mask

    # Reproducibility: seed a CPU generator; log the seed for stochastic strategies.
    # A fresh torch.Generator() starts from a fixed state, so when no seed is given we
    # reseed from entropy — otherwise "unseeded" draws would repeat identically across calls.
    seed = config.seed
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(int(seed))
    else:
        generator.seed()
    if config.strategy in _STOCHASTIC_STRATEGIES:
        if seed is None:
            logger.warning(
                f"Fill strategy '{config.strategy}' is stochastic but no seed was set; "
                f"results are not reproducible. Set FillConfig.seed for reproducibility."
            )
        else:
            logger.info(f"Fill strategy '{config.strategy}' using seed={seed}.")

    if inner_gap > 0:
        logger.warning(
            f"Design length {design_length} is not a multiple of bin size {bin_size}; "
            f"filling a {inner_gap} bp inner alignment gap with N (marked as fill)."
        )

    # Source for composition-based strategies. Hardening with argmax here would turn N and
    # padding into A, so the shuffle could not hold them fixed or split runs around them.
    pad_vec = torch.tensor(ONEHOT_PAD, device=device, dtype=dtype)
    source = torch.where(source_mask.unsqueeze(-1), design.detach(), pad_vec)
    ctx = FillContext(
        source=source,
        n_left=left_pad,
        n_right=right_pad,
        device=device,
        dtype=dtype,
        generator=generator,
        seed=seed,
        strategy_kwargs=config.strategy_kwargs,
    )
    left_fill, right_fill = FILL_STRATEGIES[config.strategy](ctx)

    n_vec = torch.tensor(ONEHOT_N, device=device, dtype=dtype)
    inner_left_block = n_vec.view(1, 1, NUM_BASES).expand(batch_size, inner_left, NUM_BASES)
    inner_right_block = n_vec.view(1, 1, NUM_BASES).expand(batch_size, inner_right, NUM_BASES)

    padded = torch.cat([left_fill, inner_left_block, design, inner_right_block, right_fill], dim=1)
    if padded.shape[1] != target_length:
        msg = (
            f"Internal error: filled length {padded.shape[1]} != target_length {target_length} "
            f"(left_pad={left_pad}, inner={inner_gap}, design={design_length}, right_pad={right_pad})."
        )
        logger.error(msg)
        raise ValueError(msg)

    content_mask = torch.full((batch_size, target_length), CONTENT_MASK_FILL, dtype=torch.bool, device=device)
    insert_start = geometry.insert_start
    content_mask[:, insert_start : insert_start + design_length] = source_mask

    return padded, content_mask
