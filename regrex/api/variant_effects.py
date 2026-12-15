"""Public variant effect prediction: input conversion over `regrex.interpretation.variant_effects`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from regrex.data.inputs.variant_data import VariantData
from regrex.interpretation.variant_effects import (
    VariantEffects,
    VariantProfiles,
    predict_variant_effects,
    predict_variant_profiles,
)
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.models.base import BaseModel

    from .model import Model

logger = setup_logger(__name__)

_VCF_SUFFIXES = (".vcf", ".vcf.gz", ".vcf.bgz", ".bcf")

__all__ = ["VariantEffects", "VariantProfiles", "score_variants", "variant_profiles"]


def _scoring_inputs(
    caller: str,
    model: Model,
    variants: VariantData | str | Path,
    fasta: str | Path | None,
    max_variants: int | None,
) -> tuple[BaseModel, VariantData]:
    """Return the module of *model* and *variants* as a ``VariantData`` of its input length."""
    from .model import Model

    if not isinstance(model, Model):
        msg = f"{caller} requires a regrex.Model; use Model.from_module() for a BaseModel."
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
    return module, variants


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
    variant_flank_bins: int | None = None,
    average_reverse_complement: bool = False,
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

    A name must identify one channel in the selected head; use an index for repeated names.
    Selected tracks must have distinct names, and the variant metadata must not
    already hold a ``ref_``, ``alt_``, ``delta_`` or ``log2fc_`` column of a
    selected track: each prediction gets its own column in
    ``VariantEffects.to_dataframe``.

    ``bins`` reduces over a fixed range of output bins; ``variant_flank_bins``
    reduces over the bin that holds each variant and that many bins on each
    side, which keeps a local effect from being diluted by a long output.

    ``average_reverse_complement`` also predicts the reverse complement of
    every window and averages the two, which removes strand bias for unstranded
    tracks at twice the forward passes.

    Records the loaders cannot score (indels, unknown chromosomes, a REF allele
    that disagrees with the FASTA) are left out; ``VariantEffects.skipped``
    counts them by reason. ``VariantEffects.log2_fold_change`` gives the ratio
    of the predictions where a difference is not the right scale.
    """
    module, variants = _scoring_inputs("score_variants", model, variants, fasta, max_variants)
    return predict_variant_effects(
        module,
        variants,
        tracks=tracks,
        species=species,
        batch_size=batch_size,
        reduce_bins=reduce_bins,
        bins=bins,
        variant_flank_bins=variant_flank_bins,
        average_reverse_complement=average_reverse_complement,
    )


def variant_profiles(
    model: Model,
    variants: VariantData | str | Path,
    *,
    fasta: str | Path | None = None,
    tracks: str | int | Sequence[str | int] | None = None,
    species: str | None = None,
    batch_size: int = 32,
    average_reverse_complement: bool = False,
    max_variants: int | None = None,
) -> VariantProfiles:
    """Predict REF and ALT in every output bin for each variant, shaped ``(N, output_bins, C)``.

    Example:
        >>> effects = regrex.score_variants(model, variants, tracks="D1_MSN")
        >>> strongest = np.abs(effects.delta[:, 0]).argsort()[-5:].tolist()
        >>> profiles = regrex.variant_profiles(model, variants[strongest], tracks="D1_MSN")

    Where `score_variants` keeps one value per variant and track, this keeps the whole
    output, so it shows where along the sequence a variant changes the prediction. Use it
    for the variants of interest rather than a whole file: the result holds
    ``output_bins`` values per variant and track. Inputs, tracks and species are as for
    `score_variants`, and the model is run the same way.
    """
    module, variants = _scoring_inputs("variant_profiles", model, variants, fasta, max_variants)
    return predict_variant_profiles(
        module,
        variants,
        tracks=tracks,
        species=species,
        batch_size=batch_size,
        average_reverse_complement=average_reverse_complement,
    )
