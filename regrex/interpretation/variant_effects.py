"""Variant effect prediction: paired reference and alternate predictions for a `BaseModel`.

The scoring path shared by the public Python API (`regrex.score_variants`,
`regrex.variant_profiles`) and the Hydra `variant_effects` runner. They only convert their
inputs and hand a model and a `VariantData` to `predict_variant_effects` or
`predict_variant_profiles`.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from tqdm import tqdm

from regrex.data.inputs.variant_data import VariantData
from regrex.interpretation.utils import eval_mode
from regrex.models.base import BaseModel, model_output_geometry
from regrex.models.forward import forward_with_content_mask
from regrex.utils.crop_geometry import center_crop_bins_to_bp, center_crop_bounds
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import reverse_complement
from regrex.utils.sequence_utils import content_mask_for_padding

logger = setup_logger(__name__)

#: Prefixes of the per-track columns `VariantEffects.to_dataframe` adds: REF, ALT and ALT minus REF.
_PREDICTION_COLUMN_PREFIXES = ("ref", "alt", "delta")
#: Digest size used to recognise identical reference windows; 16 bytes makes a collision
#: between different windows practically impossible.
_REFERENCE_DIGEST_BYTES = 16
#: Prefix of the optional per-track log2 fold change column of `VariantEffects.to_dataframe`.
_LOG2_FOLD_CHANGE_PREFIX = "log2fc"


def _prediction_columns(track: str) -> tuple[str, ...]:
    """Names of the REF, ALT and delta columns of ``track``, in that order."""
    return tuple(f"{prefix}_{track}" for prefix in _PREDICTION_COLUMN_PREFIXES)


def _log2_fold_change_column(track: str) -> str:
    return f"{_LOG2_FOLD_CHANGE_PREFIX}_{track}"


@dataclass(frozen=True, eq=False)
class VariantEffects:
    """Paired predictions in selected track order, all shaped ``(N, C)``.

    ``delta`` is ALT minus REF after the requested output-bin reduction.
    ``variants`` carries the input metadata in row order. Predictions are in
    model-output units; they are not measured biological effects.
    ``skipped`` counts the input records the loader left out, by reason (see
    `VariantData.skipped`); it is empty when every record was scored.
    """

    variants: pd.DataFrame
    tracks: tuple[str, ...]
    reference: npt.NDArray[np.float32]
    alternate: npt.NDArray[np.float32]
    delta: npt.NDArray[np.float32]
    skipped: Mapping[str, int] = field(default_factory=dict)

    def log2_fold_change(self, pseudocount: float = 0.0) -> npt.NDArray[np.float32]:
        """Return ``log2((ALT + pseudocount) / (REF + pseudocount))``, shape ``(N, C)``.

        A fold change compares predictions on a ratio scale, so it is defined only where
        both are positive. Models whose outputs can be zero or negative, such as
        log-scale outputs, are compared with ``delta`` instead.

        Raises:
            ValueError: If ``pseudocount`` is negative or non-finite, or a REF or ALT
                prediction is not finite and positive after adding it.
        """
        if pseudocount < 0:
            msg = f"pseudocount must not be negative; got {pseudocount}."
            logger.error(msg)
            raise ValueError(msg)
        if not np.isfinite(pseudocount):
            msg = f"pseudocount must be finite; got {pseudocount}."
            logger.error(msg)
            raise ValueError(msg)
        reference = self.reference.astype(np.float64) + pseudocount
        alternate = self.alternate.astype(np.float64) + pseudocount
        not_positive = int(
            ((~np.isfinite(reference)) | (~np.isfinite(alternate)) | (reference <= 0) | (alternate <= 0)).sum()
        )
        if not_positive:
            msg = (
                f"log2 fold change needs positive predictions, but {not_positive} of {reference.size} "
                f"REF/ALT pairs are not finite and positive after adding pseudocount={pseudocount:g}. "
                "Pass a larger pseudocount, "
                "or use delta for a model whose outputs can be zero or negative."
            )
            logger.error(msg)
            raise ValueError(msg)
        return np.log2(alternate / reference).astype(np.float32)

    def to_dataframe(self, *, log2_fold_change: bool = False, pseudocount: float = 0.0) -> pd.DataFrame:
        """Return variant metadata and one REF, ALT and delta column per track.

        With ``log2_fold_change``, a ``log2fc_<track>`` column follows each delta column,
        computed by `log2_fold_change` with ``pseudocount``.
        """
        frame = self.variants.reset_index(drop=True).copy()
        fold_change = self.log2_fold_change(pseudocount) if log2_fold_change else None
        for index, track in enumerate(self.tracks):
            ref_column, alt_column, delta_column = _prediction_columns(track)
            frame[ref_column] = self.reference[:, index]
            frame[alt_column] = self.alternate[:, index]
            frame[delta_column] = self.delta[:, index]
            if fold_change is not None:
                frame[_log2_fold_change_column(track)] = fold_change[:, index]
        return frame


@dataclass(frozen=True, eq=False)
class VariantProfiles:
    """Paired predictions along the model output, both shaped ``(N, output_bins, C)``.

    ``reference`` and ``alternate`` hold every output bin of the selected tracks, in
    selected track order, so they show where along the output a variant changes the
    prediction. ``variants`` carries the input metadata in row order. Predictions are in
    model-output units; they are not measured biological effects.
    """

    variants: pd.DataFrame
    tracks: tuple[str, ...]
    reference: npt.NDArray[np.float32]
    alternate: npt.NDArray[np.float32]

    @property
    def delta(self) -> npt.NDArray[np.float32]:
        """ALT minus REF in every output bin, shape ``(N, output_bins, C)``."""
        return self.alternate - self.reference


def resolve_variant_tracks(
    model: BaseModel, tracks: str | int | Sequence[str | int] | None, species: str | None
) -> tuple[list[int], list[str]]:
    """Resolve ``tracks`` to distinct indices and distinctly named tracks, in the requested order."""
    if tracks is None:
        names = model.track_names_for_species(species)
        if len(names) != 1:
            msg = "Choose tracks for a multi-track model."
            logger.error(msg)
            raise ValueError(msg)
        tracks = 0
    track_indices, track_names = model.resolve_tracks(tracks, species)
    requested = [tracks] if isinstance(tracks, (str, int)) else tracks
    requested_names = {track for track in requested if isinstance(track, str)}
    if requested_names:
        counts = Counter(model.track_names_for_species(species))
        ambiguous = sorted(name for name in requested_names if counts[name] > 1)
        if ambiguous:
            msg = f"Ambiguous track names {ambiguous} in the selected head. Use the intended channel index."
            logger.error(msg)
            raise ValueError(msg)
    if not track_indices or len(set(track_indices)) != len(track_indices):
        msg = "tracks must be nonempty and unique."
        logger.error(msg)
        raise ValueError(msg)
    shared_names = sorted({name for name in track_names if track_names.count(name) > 1})
    if shared_names:
        msg = (
            f"Selected tracks share the names {shared_names}, so their predictions cannot be told apart. "
            "Score tracks with the same name in separate calls, one index each."
        )
        logger.error(msg)
        raise ValueError(msg)
    return track_indices, track_names


def _select_prediction_head(
    output: torch.Tensor | dict[str, torch.Tensor],
    species: str | None,
    requires_named_head: bool,
    expected_shape: tuple[int, int, int],
) -> torch.Tensor:
    """Select the requested species and check (B, output_bins, C) before indexing tracks."""
    if isinstance(output, dict):
        if species is None or species not in output:
            msg = f"Requested species {species!r} is missing from model output. Available heads: {list(output)}."
            logger.error(msg)
            raise ValueError(msg)
        output = output[species]
    elif requires_named_head:
        msg = f"Cannot select species {species!r} from an unlabeled tensor. Return predictions keyed by species."
        logger.error(msg)
        raise ValueError(msg)
    if output.shape != expected_shape:
        msg = f"Expected model output {expected_shape} (B, output_bins, C) for species {species!r}; got {tuple(output.shape)}."
        logger.error(msg)
        raise ValueError(msg)
    return output


def _predict_pairs(
    model: BaseModel,
    variants: VariantData,
    *,
    species: str | None,
    batch_size: int,
    summarise: Callable[[torch.Tensor, npt.NDArray[np.int64]], torch.Tensor],
    summary_shape: tuple[int, ...],
    windows: npt.NDArray[np.int64] | None = None,
    average_reverse_complement: bool = False,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Predict the REF and ALT window of every variant and keep a summary of each prediction.

    The one place the model is run on variants: on its current device, in evaluation mode
    with every module's mode put back afterwards, without gradients, and with the content
    mask of padded windows. Variants that share a reference window, such as every
    substitution at one locus, share one reference prediction.

    Args:
        model: The model to score with.
        variants: Paired REF and ALT windows ``(N, input_length)`` of the model's input length.
        species: Species whose output is used; required for a multi-species model.
        batch_size: Variants per forward pass; each pass holds ``2 * batch_size`` windows.
        summarise: Maps predictions ``(B, output_bins, C)`` for the variants ``rows``
            ``(B,)`` to the tensor kept for each, ``(B, *summary_shape)``.
        summary_shape: Shape of one summary, used when there are no variants.
        windows: Bin ranges ``(N, 2)`` when ``summarise`` reduces each variant over its own
            bins; two variants then share a reference prediction only if their ranges agree.
        average_reverse_complement: Also predict the reverse complement of every window and
            average the two summaries, with the reversed prediction's bins put back in
            forward-strand order.

    Returns:
        The REF and ALT summaries, each ``(N, *summary_shape)``, float32.
    """
    if variants.input_length != model.input_length:
        msg = f"Variant window length {variants.input_length} differs from model input length {model.input_length}."
        logger.error(msg)
        raise ValueError(msg)
    if batch_size <= 0:
        msg = "batch_size must be positive."
        logger.error(msg)
        raise ValueError(msg)
    if average_reverse_complement:
        declared_profile = model_output_geometry(model) == "profile"
        if declared_profile:
            covered_start, covered_end = center_crop_bins_to_bp(model.input_length, model.bin_size, model.output_bins)
        else:
            covered_start, covered_end = center_crop_bounds(model.input_length, model.output_length_bp)
        if (declared_profile or model.output_bins > 1) and covered_start != model.input_length - covered_end:
            msg = (
                f"average_reverse_complement needs an output centred on the input, but {type(model).__name__} "
                f"covers input positions [{covered_start}, {covered_end}) of {model.input_length}. Reversing "
                "the input shifts the output bins. Score this model without average_reverse_complement."
            )
            logger.error(msg)
            raise ValueError(msg)

    device = next(model.parameters()).device
    target_names = model.target_names
    requires_named_head = isinstance(target_names, dict) and len(target_names) > 1
    track_count = len(model.track_names_for_species(species))
    n_variants = len(variants)
    geometry = variants.metadata()
    left_pad = np.asarray([row["left_pad"] for row in geometry], dtype=np.int64)  # (N,)
    right_pad = np.asarray([row["right_pad"] for row in geometry], dtype=np.int64)  # (N,)
    wt_sequences, alt_sequences = variants.wt_sequences, variants.alt_sequences  # (N, input_length) each

    # Variants that share a reference window (and its bins) share one reference prediction.
    first_rows, group = _reference_groups(wt_sequences, windows)
    if len(first_rows) < n_variants:
        logger.info("Scoring %d distinct reference window(s) for %d variant(s).", len(first_rows), n_variants)
    # Sequences to predict: the distinct reference windows, then every alternate window.
    source_rows = np.concatenate([first_rows, np.arange(n_variants, dtype=np.int64)])
    is_alternate = np.concatenate([np.zeros(len(first_rows), dtype=bool), np.ones(n_variants, dtype=bool)])

    def predict(sequences: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Predictions ``(B, output_bins, C)`` of the selected species for ``sequences`` ``(B, input_length)``."""
        output = forward_with_content_mask(model, sequences, content_mask=mask)
        output = _select_prediction_head(
            output, species, requires_named_head, (len(sequences), model.output_bins, track_count)
        )
        return output.float() if output.dtype in (torch.float16, torch.bfloat16) else output

    chunks: list[npt.NDArray[np.float32]] = []
    sequences_per_pass = 2 * batch_size  # a REF and an ALT window per variant, as when they were paired
    with (
        torch.no_grad(),
        eval_mode(model),
        tqdm(total=len(source_rows), desc="Scoring variants", unit="seq") as progress,
    ):
        for start in range(0, len(source_rows), sequences_per_pass):
            rows = source_rows[start : start + sequences_per_pass]
            from_alternate = torch.as_tensor(
                is_alternate[start : start + sequences_per_pass], device=wt_sequences.device
            ).unsqueeze(1)
            row_index = torch.from_numpy(rows)
            sequences = torch.where(from_alternate, alt_sequences[row_index], wt_sequences[row_index]).to(device)
            mask = torch.from_numpy(content_mask_for_padding(left_pad[rows], right_pad[rows], model.input_length))
            mask = mask.to(device)  # (B, input_length)
            summary = summarise(predict(sequences, mask), rows)
            if average_reverse_complement:
                # Reverse the bins so the prediction is back in the forward strand's coordinates.
                flipped = predict(reverse_complement(sequences), mask.flip(1)).flip(1)
                summary = (summary + summarise(flipped, rows)) / 2
            chunks.append(summary.to(torch.float32).cpu().numpy())
            progress.update(len(rows))
    summaries = np.concatenate(chunks) if chunks else np.empty((0, *summary_shape), dtype=np.float32)
    return summaries[: len(first_rows)][group], summaries[len(first_rows) :]


def variant_bin_windows(model: BaseModel, variants: VariantData, flank_bins: int) -> npt.NDArray[np.int64]:
    """Output bins around each variant: half-open ``[first, last)`` per variant, shape ``(N, 2)``.

    The window is the output bin that holds the variant and ``flank_bins`` bins on each
    side, clipped to the model's output. The output covers the central
    ``output_bins * bin_size`` positions of the input, so a variant in the flank a model
    crops away has no bin.

    Raises:
        ValueError: If ``flank_bins`` is negative, the model's output is not a profile
            along the sequence, or a variant lies outside the positions the output covers.
    """
    if flank_bins < 0:
        msg = f"variant_flank_bins must not be negative; got {flank_bins}."
        logger.error(msg)
        raise ValueError(msg)
    if model_output_geometry(model) == "scalar" or model.output_length_bp > model.input_length:
        msg = (
            f"{type(model).__name__} does not predict a profile along the sequence, so there is no output bin "
            "at a variant. Omit variant_flank_bins for this model."
        )
        logger.error(msg)
        raise ValueError(msg)
    if model_output_geometry(model) == "profile":
        covered_start, covered_end = center_crop_bins_to_bp(model.input_length, model.bin_size, model.output_bins)
    else:
        covered_start, covered_end = center_crop_bounds(model.input_length, model.output_length_bp)
    offsets = variants.variant_offsets()  # (N,)
    outside = int(((offsets < covered_start) | (offsets >= covered_end)).sum())
    if outside:
        msg = (
            f"{outside} of {len(offsets)} variant(s) lie outside input positions [{covered_start}, {covered_end}), "
            "the part of the window the model's output covers, so they have no output bin. This happens when a "
            "window was shifted to stay inside a chromosome; score those variants without variant_flank_bins."
        )
        logger.error(msg)
        raise ValueError(msg)
    variant_bin = (offsets - covered_start) // model.bin_size
    first = np.clip(variant_bin - flank_bins, 0, None)
    last = np.clip(variant_bin + flank_bins + 1, None, model.output_bins)
    return np.stack([first, last], axis=1).astype(np.int64)


def _reference_groups(
    wt_sequences: torch.Tensor, windows: npt.NDArray[np.int64] | None
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Group variants whose reference prediction is the same.

    Two variants share a reference prediction when their reference windows ``(input_length,)``
    are identical and, with ``windows`` ``(N, 2)``, they are reduced over the same bins.

    Returns:
        ``first_rows`` ``(U,)``, the first variant of each of the ``U`` groups, and ``group``
        ``(N,)``, the group of every variant, so ``first_rows[group]`` maps each variant to
        the row whose reference prediction it uses.
    """
    groups: dict[bytes, int] = {}
    first_rows: list[int] = []
    group = np.empty(len(wt_sequences), dtype=np.int64)
    for row in range(len(wt_sequences)):
        key = hashlib.blake2b(wt_sequences[row].cpu().numpy().tobytes(), digest_size=_REFERENCE_DIGEST_BYTES)
        if windows is not None:
            key.update(windows[row].tobytes())
        digest = key.digest()
        if digest not in groups:
            groups[digest] = len(first_rows)
            first_rows.append(row)
        group[row] = groups[digest]
    return np.asarray(first_rows, dtype=np.int64), group


def predict_variant_effects(
    model: BaseModel,
    variants: VariantData,
    *,
    tracks: str | int | Sequence[str | int] | None = None,
    species: str | None = None,
    batch_size: int = 32,
    reduce_bins: Literal["sum", "mean"] = "sum",
    bins: tuple[int, int] | None = None,
    variant_flank_bins: int | None = None,
    average_reverse_complement: bool = False,
) -> VariantEffects:
    """Predict REF, ALT and ALT minus REF for every variant, reduced over output bins.

    The model is used on its current device. It is scored in evaluation mode, so dropout
    and batch statistics do not change the predictions, and every module's training mode
    is put back afterwards. Padded windows are scored with their content mask. Variants
    that share a reference window, such as every substitution at one locus, share one
    reference prediction.

    Args:
        model: The model to score with.
        variants: Paired REF and ALT windows ``(N, input_length)`` of the model's input length.
        tracks: Track names or indices, returned in this order. May be omitted only for a
            single-track model. Selected tracks must have distinct names.
        species: Species whose tracks are scored; required for a multi-species model.
        batch_size: Variants per forward pass; each pass holds ``2 * batch_size`` windows.
        reduce_bins: How the output bins are reduced, ``"sum"`` or ``"mean"``.
        bins: Half-open range ``(first, last)`` of output bins to reduce over; all bins
            when omitted.
        variant_flank_bins: Reduce over the output bin that holds each variant and this
            many bins on each side instead (see `variant_bin_windows`), so a local effect
            is not diluted by the rest of a long output. Cannot be combined with ``bins``.
        average_reverse_complement: Also predict the reverse complement of every window
            and average the two predictions, bin by bin, which removes the model's strand
            bias and doubles the forward passes. The tracks are averaged as they are, so
            this suits unstranded tracks; a stranded track would need its opposite-strand
            partner instead.

    Returns:
        The predictions ``(N, C)`` in selected track order, with the variant metadata and
        the counts of records the loader left out.

    Raises:
        ValueError: If the window length differs from the model's input length, an option
            is out of range or does not suit the model's output, the selected tracks are
            empty, repeated or share a name, or
            the variant metadata already holds a ``ref_``, ``alt_``, ``delta_`` or
            ``log2fc_`` column of a selected track (each prediction gets its own column in
            `VariantEffects.to_dataframe`).
    """
    if reduce_bins not in ("sum", "mean"):
        msg = "reduce_bins must be 'sum' or 'mean'."
        logger.error(msg)
        raise ValueError(msg)
    if bins is not None and (len(bins) != 2 or not 0 <= bins[0] < bins[1] <= model.output_bins):
        msg = f"bins must be a nonempty range within [0, {model.output_bins}]."
        logger.error(msg)
        raise ValueError(msg)
    if bins is not None and variant_flank_bins is not None:
        msg = "Pass bins or variant_flank_bins, not both: each chooses the output bins to reduce over."
        logger.error(msg)
        raise ValueError(msg)
    windows = None if variant_flank_bins is None else variant_bin_windows(model, variants, variant_flank_bins)
    track_indices, track_names = resolve_variant_tracks(model, tracks, species)
    taken = sorted(
        {column for name in track_names for column in (*_prediction_columns(name), _log2_fold_change_column(name))}
        & set(variants.metadata_df.columns)
    )
    if taken:
        msg = (
            f"Variant metadata already has the columns {taken}, which hold the predictions in "
            "VariantEffects.to_dataframe(). Rename them in metadata_df before scoring."
        )
        logger.error(msg)
        raise ValueError(msg)

    def reduce(output: torch.Tensor, rows: npt.NDArray[np.int64]) -> torch.Tensor:
        """Reduce predictions ``(B, output_bins, C)`` for variants ``rows`` to ``(B, C)`` over their bins."""
        if windows is None:
            selected = output[:, slice(*bins) if bins is not None else slice(None), :][:, :, track_indices]
            return selected.sum(dim=1) if reduce_bins == "sum" else selected.mean(dim=1)
        rows_windows = torch.from_numpy(windows[rows]).to(output.device)  # (B, 2)
        bin_index = torch.arange(output.shape[1], device=output.device)
        in_window = ((bin_index >= rows_windows[:, :1]) & (bin_index < rows_windows[:, 1:])).unsqueeze(-1)
        reduced = output[:, :, track_indices].masked_fill(~in_window, 0).sum(dim=1)
        return reduced / in_window.sum(dim=1) if reduce_bins == "mean" else reduced

    reference, alternate = _predict_pairs(
        model,
        variants,
        species=species,
        batch_size=batch_size,
        summarise=reduce,
        summary_shape=(len(track_names),),
        windows=windows,
        average_reverse_complement=average_reverse_complement,
    )
    skipped = variants.skipped
    if skipped:
        logger.warning(
            "Scored %d variant(s); %d input record(s) were left out while loading, by reason: %s",
            len(reference),
            sum(skipped.values()),
            skipped,
        )
    return VariantEffects(
        variants.metadata_df.copy(), tuple(track_names), reference, alternate, alternate - reference, skipped
    )


def predict_variant_profiles(
    model: BaseModel,
    variants: VariantData,
    *,
    tracks: str | int | Sequence[str | int] | None = None,
    species: str | None = None,
    batch_size: int = 32,
    average_reverse_complement: bool = False,
) -> VariantProfiles:
    """Predict REF and ALT in every output bin for every variant.

    Use it to see where along the output a variant changes the prediction, for a handful
    of variants: the result holds ``output_bins`` values per variant and track, where
    `predict_variant_effects` keeps one. The model is run exactly as there.

    Args:
        model: The model to score with.
        variants: Paired REF and ALT windows ``(N, input_length)`` of the model's input length.
        tracks: Track names or indices, returned in this order. May be omitted only for a
            single-track model. Selected tracks must have distinct names.
        species: Species whose tracks are scored; required for a multi-species model.
        batch_size: Variants per forward pass; each pass holds ``2 * batch_size`` windows.
        average_reverse_complement: Also predict the reverse complement of every window
            and average the two profiles bin by bin, as in `predict_variant_effects`.

    Returns:
        The predictions ``(N, output_bins, C)`` in selected track order, with the variant
        metadata.

    Raises:
        ValueError: If the window length differs from the model's input length,
            ``batch_size`` is not positive, ``average_reverse_complement`` does not suit the
            model's output, or the selected tracks are empty, repeated or share a name.
    """
    track_indices, track_names = resolve_variant_tracks(model, tracks, species)

    def select(output: torch.Tensor, rows: npt.NDArray[np.int64]) -> torch.Tensor:
        """Keep the selected tracks of predictions ``(B, output_bins, C)``."""
        return output[:, :, track_indices]

    reference, alternate = _predict_pairs(
        model,
        variants,
        species=species,
        batch_size=batch_size,
        summarise=select,
        summary_shape=(model.output_bins, len(track_names)),
        average_reverse_complement=average_reverse_complement,
    )
    return VariantProfiles(variants.metadata_df.copy(), tuple(track_names), reference, alternate)
