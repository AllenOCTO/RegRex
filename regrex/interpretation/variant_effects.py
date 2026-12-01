"""Variant effect prediction: paired reference and alternate predictions for a `BaseModel`.

The scoring path shared by `regrex.score_variants` and the Hydra `variant_effects` runner.
Both only convert their inputs and hand a model and a `VariantData` to
`predict_variant_effects`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from tqdm import tqdm

from regrex.data.inputs.variant_data import VariantData
from regrex.interpretation.utils import eval_mode
from regrex.models.base import BaseModel
from regrex.models.forward import forward_with_content_mask
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_utils import content_mask_for_padding

logger = setup_logger(__name__)

#: Prefixes of the per-track columns `VariantEffects.to_dataframe` adds: REF, ALT and ALT minus REF.
_PREDICTION_COLUMN_PREFIXES = ("ref", "alt", "delta")


def _prediction_columns(track: str) -> tuple[str, ...]:
    """Names of the REF, ALT and delta columns of ``track``, in that order."""
    return tuple(f"{prefix}_{track}" for prefix in _PREDICTION_COLUMN_PREFIXES)


@dataclass(frozen=True, eq=False)
class VariantEffects:
    """Paired predictions in selected track order, all shaped ``(N, C)``.

    ``delta`` is ALT minus REF after the requested output-bin reduction.
    ``variants`` carries the input metadata in row order. Predictions are in
    model-output units; they are not measured biological effects.
    """

    variants: pd.DataFrame
    tracks: tuple[str, ...]
    reference: npt.NDArray[np.float32]
    alternate: npt.NDArray[np.float32]
    delta: npt.NDArray[np.float32]

    def to_dataframe(self) -> pd.DataFrame:
        """Return variant metadata and one REF, ALT and delta column per track."""
        frame = self.variants.reset_index(drop=True).copy()
        for index, track in enumerate(self.tracks):
            ref_column, alt_column, delta_column = _prediction_columns(track)
            frame[ref_column] = self.reference[:, index]
            frame[alt_column] = self.alternate[:, index]
            frame[delta_column] = self.delta[:, index]
        return frame


def predict_variant_effects(
    model: BaseModel,
    variants: VariantData,
    *,
    tracks: str | int | Sequence[str | int] | None = None,
    species: str | None = None,
    batch_size: int = 32,
    reduce_bins: Literal["sum", "mean"] = "sum",
    bins: tuple[int, int] | None = None,
) -> VariantEffects:
    """Predict REF, ALT and ALT minus REF for every variant, reduced over output bins.

    The model is used on its current device. It is scored in evaluation mode, so dropout
    and batch statistics do not change the predictions, and every module's training mode
    is put back afterwards. Padded windows are scored with their content mask.

    Args:
        model: The model to score with.
        variants: Paired REF and ALT windows ``(N, input_length)`` of the model's input length.
        tracks: Track names or indices, returned in this order. May be omitted only for a
            single-track model. Selected tracks must have distinct names.
        species: Species whose tracks are scored; required for a multi-species model.
        batch_size: Variants per forward pass; each pass holds the REF and ALT windows.
        reduce_bins: How the output bins are reduced, ``"sum"`` or ``"mean"``.
        bins: Half-open range ``(first, last)`` of output bins to reduce over; all bins
            when omitted.

    Returns:
        The predictions ``(N, C)`` in selected track order, with the variant metadata.

    Raises:
        ValueError: If the window length differs from the model's input length, an option
            is out of range, the selected tracks are empty, repeated or share a name, or
            the variant metadata already holds a ``ref_``, ``alt_`` or ``delta_`` column of
            a selected track (each prediction gets its own column in
            `VariantEffects.to_dataframe`).
    """
    if variants.input_length != model.input_length:
        msg = f"Variant window length {variants.input_length} differs from model input length {model.input_length}."
        logger.error(msg)
        raise ValueError(msg)
    if batch_size <= 0:
        msg = "batch_size must be positive."
        logger.error(msg)
        raise ValueError(msg)
    if reduce_bins not in ("sum", "mean"):
        msg = "reduce_bins must be 'sum' or 'mean'."
        logger.error(msg)
        raise ValueError(msg)
    if bins is not None and (len(bins) != 2 or not 0 <= bins[0] < bins[1] <= model.output_bins):
        msg = f"bins must be a nonempty range within [0, {model.output_bins}]."
        logger.error(msg)
        raise ValueError(msg)
    if tracks is None:
        names = model.track_names_for_species(species)
        if len(names) != 1:
            msg = "Choose tracks for a multi-track model."
            logger.error(msg)
            raise ValueError(msg)
        tracks = 0
    track_indices, track_names = model.resolve_tracks(tracks, species)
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
    taken = sorted(
        {column for name in track_names for column in _prediction_columns(name)} & set(variants.metadata_df.columns)
    )
    if taken:
        msg = (
            f"Variant metadata already has the columns {taken}, which hold the predictions in "
            "VariantEffects.to_dataframe(). Rename them in metadata_df before scoring."
        )
        logger.error(msg)
        raise ValueError(msg)

    device = next(model.parameters()).device
    geometry = variants.metadata()
    ref_chunks: list[npt.NDArray[np.float32]] = []
    alt_chunks: list[npt.NDArray[np.float32]] = []
    offset = 0
    with (
        torch.no_grad(),
        eval_mode(model),
        tqdm(total=len(variants), desc="Scoring variants", unit="var") as progress,
    ):
        for ref, alt, _ in variants.iter_batches(batch_size):
            count = len(ref)
            rows = geometry[offset : offset + count]
            left_pad = np.asarray([row["left_pad"] for row in rows], dtype=np.int64)
            right_pad = np.asarray([row["right_pad"] for row in rows], dtype=np.int64)
            mask = torch.from_numpy(content_mask_for_padding(left_pad, right_pad, model.input_length))
            paired = torch.cat((ref, alt), dim=0).to(device)
            paired_mask = torch.cat((mask, mask), dim=0).to(device)
            output = forward_with_content_mask(model, paired, content_mask=paired_mask)
            if isinstance(output, dict):
                output = output[species]
            if output.ndim != 3 or output.shape[0] != 2 * count:
                msg = f"Model output must be (B, output_bins, C); got {tuple(output.shape)}."
                logger.error(msg)
                raise ValueError(msg)
            selected = output[:, slice(*bins) if bins is not None else slice(None), :][:, :, track_indices]
            reduced = selected.sum(dim=1) if reduce_bins == "sum" else selected.mean(dim=1)
            ref_chunks.append(reduced[:count].to(torch.float32).cpu().numpy())
            alt_chunks.append(reduced[count:].to(torch.float32).cpu().numpy())
            offset += count
            progress.update(count)
    shape = (0, len(track_names))
    reference = np.concatenate(ref_chunks) if ref_chunks else np.empty(shape, dtype=np.float32)
    alternate = np.concatenate(alt_chunks) if alt_chunks else np.empty(shape, dtype=np.float32)
    return VariantEffects(variants.metadata_df.copy(), tuple(track_names), reference, alternate, alternate - reference)
