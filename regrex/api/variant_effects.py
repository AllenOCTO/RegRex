"""Public, in-memory variant effect prediction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from tqdm import tqdm

from regrex.data.inputs.variant_data import VariantData
from regrex.interpretation.utils import eval_mode
from regrex.models.forward import forward_with_content_mask
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_utils import content_mask_for_padding

if TYPE_CHECKING:
    from .model import Model

logger = setup_logger(__name__)

_VCF_SUFFIXES = (".vcf", ".vcf.gz", ".vcf.bgz", ".bcf")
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


def score_variants(
    model: Model,
    variants: VariantData | str | Path,
    *,
    fasta: str | Path | None = None,
    tracks: str | int | Sequence[str | int] | None = None,
    species: str | None = None,
    batch_size: int = 32,
    reduce_bins: Literal["sum", "mean"] = "sum",
    bins: tuple[int, int] | None = None,
    max_variants: int | None = None,
) -> VariantEffects:
    """Predict biallelic SNP effects from a VCF/BCF or ``VariantData``.

    The model is used on its current device. It is scored in evaluation mode,
    so dropout and batch statistics do not change the predictions, and every
    module's training mode is put back afterwards.
    Only VCF/BCF paths are accepted directly, and they require the reference
    FASTA. Load GWAS or other delimited tables with ``VariantData.from_tsv``,
    which takes explicit column options, and paired REF/ALT windows without a
    genome with ``VariantData.from_sequences``; pass the resulting
    ``VariantData``. Unsupported variant types are handled by the loaders.

    Selected tracks must have distinct names, and the variant metadata must not
    already hold a ``ref_``, ``alt_`` or ``delta_`` column of a selected track:
    each prediction gets its own column in ``VariantEffects.to_dataframe``.
    """
    from .model import Model

    if not isinstance(model, Model):
        msg = "score_variants requires a regrex.Model; use Model.from_module() for a BaseModel."
        logger.error(msg)
        raise TypeError(msg)
    module = model.module
    if isinstance(variants, (str, Path)):
        if not str(variants).lower().endswith(_VCF_SUFFIXES):
            msg = (
                f"{variants} is not a VCF/BCF file. Load tables with VariantData.from_tsv(path, fasta_path, "
                "input_length=model.input_length, ...) or paired strings with VariantData.from_sequences(...), "
                "then pass the VariantData."
            )
            logger.error(msg)
            raise ValueError(msg)
        if fasta is None:
            msg = "fasta is required when variants is a VCF/BCF path."
            logger.error(msg)
            raise ValueError(msg)
        variants = VariantData.from_vcf(variants, fasta, input_length=module.input_length, max_variants=max_variants)
    elif not isinstance(variants, VariantData):
        msg = "variants must be a VCF/BCF path or VariantData."
        logger.error(msg)
        raise TypeError(msg)
    elif fasta is not None or max_variants is not None:
        msg = "fasta and max_variants apply only to VCF/BCF paths."
        logger.error(msg)
        raise ValueError(msg)
    if variants.input_length != module.input_length:
        msg = f"Variant window length {variants.input_length} differs from model input length {module.input_length}."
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
    if bins is not None and (len(bins) != 2 or not 0 <= bins[0] < bins[1] <= module.output_bins):
        msg = f"bins must be a nonempty range within [0, {module.output_bins}]."
        logger.error(msg)
        raise ValueError(msg)
    if tracks is None:
        names = module.track_names_for_species(species)
        if len(names) != 1:
            msg = "Choose tracks for a multi-track model."
            logger.error(msg)
            raise ValueError(msg)
        tracks = 0
    track_indices, track_names = module.resolve_tracks(tracks, species)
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

    device = next(module.parameters()).device
    geometry = variants.metadata()
    ref_chunks: list[npt.NDArray[np.float32]] = []
    alt_chunks: list[npt.NDArray[np.float32]] = []
    offset = 0
    with (
        torch.no_grad(),
        eval_mode(module),
        tqdm(total=len(variants), desc="Scoring variants", unit="var") as progress,
    ):
        for ref, alt, _ in variants.iter_batches(batch_size):
            count = len(ref)
            rows = geometry[offset : offset + count]
            left_pad = np.asarray([row["left_pad"] for row in rows], dtype=np.int64)
            right_pad = np.asarray([row["right_pad"] for row in rows], dtype=np.int64)
            mask = torch.from_numpy(content_mask_for_padding(left_pad, right_pad, module.input_length))
            paired = torch.cat((ref, alt), dim=0).to(device)
            paired_mask = torch.cat((mask, mask), dim=0).to(device)
            output = forward_with_content_mask(module, paired, content_mask=paired_mask)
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
