"""Variant effects task.

Splits the science into two layers (see ``experiment_design_plan.md`` Phase 2):

* :func:`predict_variants` — pure compute core. Given a loaded model and
  already-loaded :class:`~regrex.data.variant_data.VariantData`, returns a typed
  :class:`VariantEffectResult`. No filesystem writes, no plotting, no
  ``HydraConfig``, no W&B.
* :func:`run_variant_effects` — artifact runner. Owns config/output-dir handling,
  variant loading, TSV/plot artifacts, and ranking/selection; delegates all
  scientific computation to :func:`predict_variants`.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from regrex.inference_tasks._common import sanitize_track_name
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.data.variant_data import VariantData

logger = setup_logger(__name__)


def _empty_variant_table(variants: "VariantData", target_names: Sequence[str]) -> pd.DataFrame:
    """Return an empty result table with the same schema as a non-empty prediction."""
    columns = [
        *variants.metadata_df.columns,
        "target_idx",
        "target_name",
        *(f"delta_{target_name}" for target_name in target_names),
    ]
    return pd.DataFrame(columns=list(dict.fromkeys(columns)))


@dataclass
class VariantEffectResult:
    """Typed result of a variant-effect prediction pass.

    Produced by both the pure :func:`predict_variants` compute core and the
    :func:`run_variant_effects` artifact runner (which additionally writes
    ``table`` and derived rankings/plots to disk).

    Attributes:
        table: One row per successfully processed variant, carrying the
            passthrough metadata columns from the input ``VariantData``
            plus ``target_idx``, ``target_name``, and one ``delta_{track}``
            column per entry in `target_names` (ALT - WT, summed over
            output bins). Empty when no variants were processed.
        target_indices: Model output-track indices used for prediction, in
            the same order as `target_names`.
        target_names: Human-readable names for `target_indices`, resolved
            from `model.target_names` (and `species` for multi-species
            models).
        species: Species key used to select the model output head, or
            None for single-species models.
    """

    table: pd.DataFrame
    target_indices: list[int] = field(default_factory=list)
    target_names: list[str] = field(default_factory=list)
    species: str | None = None


def predict_variants(
    model: BaseModel,
    variants: "VariantData",
    *,
    target_indices: Sequence[int] | None = None,
    batch_size: int = 32,
    device: str | torch.device | None = None,
    species: str | None = None,
) -> VariantEffectResult:
    """Predict per-variant effect deltas for paired WT/ALT sequences.

    Pure compute core: no filesystem writes, no plotting, no ``HydraConfig``,
    no W&B. For each variant, the WT and ALT windows are run through `model`
    and the per-bin output is summed and differenced (ALT - WT) for each
    requested target track.

    Args:
        model: Model implementing BaseModel.
        variants: Paired WT/ALT sequence windows and metadata (see
            :class:`~regrex.data.variant_data.VariantData`).
        target_indices: Model output-track indices to report. If None, all
            tracks (for `species`, when the model is multi-species) are
            used, in model order.
        batch_size: Number of variants per inference batch.
        device: Device to run inference on. If None, uses the model's
            current parameter device.
        species: Species key selecting the model output head. Required
            when `model.target_names` is a dict (multi-species model).

    Returns:
        VariantEffectResult with one row per successfully processed
        variant plus the resolved target indices/names. `table` is empty
        (but still typed) when `variants` is empty.

    Raises:
        ValueError: If `batch_size` is not positive, the species is invalid,
            or a target index is outside the selected model head.
    """
    if batch_size <= 0:
        msg = f"batch_size must be positive, got {batch_size}"
        logger.error(msg)
        raise ValueError(msg)

    if isinstance(model.target_names, dict) and species is None:
        available = list(model.target_names.keys())
        msg = (
            f"Model has multiple species heads {available} but 'species' is not set. "
            f"Add species={available[0]!r} to your command."
        )
        logger.error(msg)
        raise ValueError(msg)

    resolved_target_indices, target_names = _resolve_targets(target_indices, model, species)

    if len(variants) == 0:
        return VariantEffectResult(
            table=_empty_variant_table(variants, target_names),
            target_indices=resolved_target_indices,
            target_names=target_names,
            species=species,
        )

    resolved_device = str(device) if device is not None else str(next(model.parameters()).device)
    model.to(resolved_device)
    model.eval()

    results = _run_inference(
        model, variants, resolved_target_indices, target_names, batch_size, resolved_device, species
    )

    return VariantEffectResult(
        table=pd.DataFrame(results),
        target_indices=resolved_target_indices,
        target_names=target_names,
        species=species,
    )


def run_variant_effects(
    model: BaseModel,
    cfg: DictConfig,
    output_dir: Path,
) -> VariantEffectResult:
    """Compute predicted effect of SNPs on model output and save artifacts.

    Accepts VCF/BCF/GVCF (set ``variant_effects.vcf_file``) or GWAS
    Catalog TSV (set ``variant_effects.gwas_file``).  For each variant a
    reference-genome window of ``model.input_length`` bp is centred on the
    variant position.  WT and ALT sequences are run through the model and
    the per-bin delta (ALT - WT) is summed and reported per requested
    target track. Delegates the actual prediction to :func:`predict_variants`;
    this function owns variant loading, output artifacts (TSVs, rankings,
    plots), and config/output-dir handling.

    Args:
        model: Model implementing BaseModel.
        cfg: Full inference config.
        output_dir: Directory for saved outputs.

    Returns:
        VariantEffectResult mirroring the saved ``variant_effects.tsv``
        (empty when no variants were loaded or processed).
    """
    from pyfaidx import Fasta

    from regrex.utils.sequence_encoding import PADDING_INDEX, seq_to_indices

    ve_cfg = cfg.variant_effects
    species = cfg.get("species")

    target_idx_cfg = normalize_target_idx(ve_cfg.get("target_idx", None))
    # Resolve/validate species+targets against the model up front so an invalid
    # or missing species is reported before any variant-file I/O is attempted
    # (matches pre-split error ordering).
    target_indices, target_names = _resolve_targets(target_idx_cfg, model, species)

    # Load variants via VariantData
    variant_data = _load_variant_data(ve_cfg, model.input_length)
    if len(variant_data) == 0:
        logger.warning("No valid variants to process")
        return VariantEffectResult(
            table=_empty_variant_table(variant_data, target_names),
            target_indices=target_indices,
            target_names=target_names,
            species=species,
        )

    input_length = model.input_length
    batch_size = ve_cfg.get("batch_size", 32)
    device = str(next(model.parameters()).device)

    result = predict_variants(
        model,
        variant_data,
        target_indices=target_indices,
        batch_size=batch_size,
        device=device,
        species=species,
    )

    if result.table.empty:
        logger.warning("No variants were successfully processed")
        return result

    result_df = result.table
    output_file = output_dir / ve_cfg.get("output_file", "variant_effects.tsv")
    result_df.to_csv(output_file, sep="\t", index=False)
    logger.info(f"Saved variant effects to {output_file}")

    _save_targets_metadata(result.target_names, output_file.parent)

    # Multi-track prioritization
    dpi = cfg.plot.dpi
    if len(result.target_names) > 1:
        _run_multi_track_analysis(result_df, result.target_names, ve_cfg, output_dir, dpi=dpi)

    # Per-target plots
    _generate_plots(
        result_df,
        result.target_indices,
        result.target_names,
        ve_cfg,
        model,
        cfg,
        output_dir,
        device,
        species,
        input_length,
        seq_to_indices,
        PADDING_INDEX,
        Fasta,
    )

    return result


def normalize_target_idx(target_idx_cfg: int | Sequence[int] | None) -> list[int] | None:
    """Normalize the ``variant_effects.target_idx`` config value to a list of ints.

    Public (not task-private) because :class:`~regrex.experiments.variant_effects.VariantEffectExperiment`
    reuses it to interpret the same config value without duplicating the coercion rule.
    """
    if target_idx_cfg is None:
        return None
    if isinstance(target_idx_cfg, int):
        return [target_idx_cfg]
    return list(target_idx_cfg)


def _resolve_targets(
    target_indices: Sequence[int] | None,
    model: BaseModel,
    species: str | None,
) -> tuple[list[int], list[str]]:
    """Resolve target indices and names from the model (and species, if multi-species)."""
    if isinstance(model.target_names, dict):
        sp = species
        if sp not in model.target_names:
            available = list(model.target_names.keys())
            logger.error("Species %r not in model target_names. Available: %s", sp, available)
            raise ValueError(f"Species '{sp}' not in model target_names. Available: {available}")
        all_target_names = model.target_names[sp]
    else:
        all_target_names = model.target_names

    if target_indices is None:
        resolved_indices = list(range(len(all_target_names)))
        logger.info(f"target_idx not specified; using all {len(resolved_indices)} available targets")
    else:
        invalid_indices = [
            index
            for index in target_indices
            if isinstance(index, bool) or not isinstance(index, Integral) or index < 0 or index >= len(all_target_names)
        ]
        if invalid_indices:
            msg = f"Target indices {invalid_indices} are outside the valid range [0, {len(all_target_names) - 1}]"
            logger.error(msg)
            raise ValueError(msg)
        resolved_indices = [int(index) for index in target_indices]
        seen: set[int] = set()
        duplicate_indices: list[int] = []
        for index in resolved_indices:
            if index in seen and index not in duplicate_indices:
                duplicate_indices.append(index)
            seen.add(index)
        if duplicate_indices:
            msg = f"Target indices must be unique; duplicates: {duplicate_indices}"
            logger.error(msg)
            raise ValueError(msg)

    target_names = [all_target_names[i] for i in resolved_indices]
    return resolved_indices, target_names


def _load_variant_data(ve_cfg, input_length):
    """Load variants from VCF or TSV."""
    from regrex.data.variant_data import VariantData

    vcf_file = ve_cfg.get("vcf_file", None)
    gwas_file = ve_cfg.get("gwas_file", None)
    max_variants = ve_cfg.get("max_variants")

    if vcf_file is not None:
        return VariantData.from_vcf(
            vcf_path=vcf_file,
            fasta_path=ve_cfg.fasta_file,
            input_length=input_length,
            max_variants=max_variants,
        )
    elif gwas_file is not None:
        return VariantData.from_tsv(
            tsv_path=gwas_file,
            fasta_path=ve_cfg.fasta_file,
            input_length=input_length,
            sep=ve_cfg.get("separator", "\t"),
            chr_col=ve_cfg.get("chr_col", "CHR_ID"),
            pos_col=ve_cfg.get("pos_col", "CHR_POS"),
            allele_col=ve_cfg.get("allele_col", "STRONGEST SNP-RISK ALLELE"),
            max_variants=max_variants,
        )
    else:
        logger.error("variant_effects requires either 'vcf_file' or 'gwas_file'")
        raise ValueError("variant_effects requires either 'vcf_file' or 'gwas_file' to be set")


def _run_inference(model, variant_data, target_indices, target_names, batch_size, device, species):
    """Run GPU inference on all variant pairs."""
    results: list[dict] = []
    pbar = tqdm(total=len(variant_data), desc="GPU processing", unit="var")

    for wt_batch_t, alt_batch_t, meta_batch in variant_data.iter_batches(batch_size):
        n = len(wt_batch_t)
        all_seqs = torch.cat([wt_batch_t, alt_batch_t], dim=0).to(device)  # (2n, L)
        with torch.no_grad():
            out = model(all_seqs)
            if isinstance(out, dict):
                out = out[species]
        out_summed = out.sum(dim=1)  # (2n, tracks)
        wt_out = out_summed[:n]
        alt_out = out_summed[n:]
        delta = (alt_out - wt_out).cpu().numpy()  # (n, tracks)

        for row_dict, delta_row in zip(meta_batch.to_dict("records"), delta, strict=True):
            record = dict(row_dict)
            record["target_idx"] = target_indices[0] if len(target_indices) == 1 else str(target_indices)
            record["target_name"] = target_names[0] if len(target_names) == 1 else ",".join(target_names)
            for ti, tname in zip(target_indices, target_names, strict=True):
                record[f"delta_{tname}"] = float(delta_row[ti])
            results.append(record)

        pbar.update(n)

    pbar.close()
    logger.info(f"Processed {len(results)} variants")
    return results


def _save_targets_metadata(target_names, output_dir):
    """Save targets metadata TSV."""
    targets_df = pd.DataFrame(
        {
            "index": range(len(target_names)),
            "genome": "hg38",
            "identifier": target_names,
            "description": target_names,
        }
    )
    targets_file = output_dir / "targets.txt"
    targets_df.to_csv(targets_file, sep="\t", index=False)
    logger.info(f"Saved targets metadata ({len(targets_df)} targets) to {targets_file}")


def _run_multi_track_analysis(result_df, target_names, ve_cfg, output_dir, *, dpi: int) -> None:
    """Run per-variant ranking and per-celltype selection."""
    pvr_cfg = ve_cfg.get("per_variant_ranking", {})
    if pvr_cfg.get("enabled", True):
        logger.info("Computing per-variant rankings across tracks...")
        rankings_df = _compute_variant_rankings(result_df, target_names, pvr_cfg)
        rankings_file = output_dir / pvr_cfg.get("output_file", "variant_rankings.tsv")
        rankings_df.to_csv(rankings_file, sep="\t", index=False)
        logger.info(f"Saved variant rankings to {rankings_file}")

    pcs_cfg = ve_cfg.get("per_celltype_selection", {})
    if pcs_cfg.get("enabled", True):
        logger.info("Selecting top variants per track...")
        pcs_output_dir = output_dir / pcs_cfg.get("output_dir", "top_variants_by_track")
        pcs_output_dir.mkdir(exist_ok=True)

        for track in target_names:
            filtered_df, threshold = _select_top_variants_for_track(result_df, track, pcs_cfg)
            if len(filtered_df) > 0:
                safe_track_name = sanitize_track_name(track)
                track_file = pcs_output_dir / f"{safe_track_name}_top_variants.tsv"
                filtered_df.to_csv(track_file, sep="\t", index=False)
                logger.info(f"  {track}: {len(filtered_df)} variants selected (threshold={threshold:.4f})")

                if pcs_cfg.get("save_plots", True):
                    plot_path = pcs_output_dir / f"{safe_track_name}_distribution.png"
                    _plot_track_distribution(result_df, track, threshold, plot_path, dpi=dpi)
            else:
                logger.warning(f"  {track}: No variants passed selection criteria")

        logger.info(f"Saved per-track results to {pcs_output_dir}")


def _compute_variant_rankings(
    result_df: pd.DataFrame,
    target_names: list[str],
    cfg: dict,
) -> pd.DataFrame:
    """Rank variants by effect across multiple tracks.

    For each track, computes:
    - rank_{track}: Rank by absolute delta (1 = largest effect)
    - percentile_{track}: Percentile of absolute delta (0-100)
    - is_top_{k}_{track}: Boolean flag for top-k variants (optional)

    Args:
        result_df: DataFrame with delta_{track} columns.
        target_names: List of track names.
        cfg: Per-variant ranking config.

    Returns:
        DataFrame with per-variant ranking statistics.
    """
    from typing import Any

    flag_threshold_k = cfg.get("flag_threshold_k", 100)
    include_percentiles = cfg.get("include_percentiles", True)
    include_binary_flags = cfg.get("include_binary_flags", True)

    new_columns: dict[str, Any] = {}

    for track in target_names:
        delta_col = f"delta_{track}"
        if delta_col not in result_df.columns:
            continue

        abs_deltas = result_df[delta_col].abs()

        # Rank by absolute effect (largest = rank 1)
        new_columns[f"rank_{track}"] = abs_deltas.rank(ascending=False, method="min").astype(int)

        if include_percentiles:
            new_columns[f"percentile_{track}"] = abs_deltas.rank(pct=True) * 100

        if include_binary_flags:
            new_columns[f"is_top{flag_threshold_k}_{track}"] = new_columns[f"rank_{track}"] <= flag_threshold_k

    # Count how many tracks show top-k effects
    if include_binary_flags:
        flag_cols = [f"is_top{flag_threshold_k}_{track}" for track in target_names]
        flag_cols = [c for c in flag_cols if c in new_columns]
        if flag_cols:
            new_columns["n_tracks_significant"] = sum(new_columns[c] for c in flag_cols).astype(int)

    rankings = pd.concat([result_df, pd.DataFrame(new_columns)], axis=1)
    return rankings


def _select_top_variants_for_track(
    result_df: pd.DataFrame,
    track_name: str,
    cfg: dict,
) -> tuple[pd.DataFrame, float]:
    """Select top variants for a specific track using configured method.

    Args:
        result_df: DataFrame with delta_{track} columns.
        track_name: Name of the track to analyze.
        cfg: per_celltype_selection config section.

    Returns:
        Tuple of (filtered DataFrame, threshold used).
    """
    delta_col = f"delta_{track_name}"
    if delta_col not in result_df.columns:
        return pd.DataFrame(), 0.0

    abs_deltas = result_df[delta_col].abs()
    method = cfg.get("method", "top_k")

    if method == "top_k":
        k = cfg.get("top_k", 100)
        k = min(k, len(abs_deltas))
        threshold = abs_deltas.nlargest(k).min() if k > 0 else 0.0
        mask = abs_deltas >= threshold

    elif method == "fixed_threshold":
        threshold = cfg.get("fixed_threshold", 0.1)
        mask = abs_deltas >= threshold

    elif method == "percentile":
        pct = cfg.get("percentile", 95)
        threshold = abs_deltas.quantile(pct / 100.0)
        mask = abs_deltas >= threshold

    elif method == "adaptive_threshold":
        threshold, mask = _adaptive_threshold(abs_deltas, cfg)

    else:
        logger.warning(f"Unknown selection method {method!r}, using top_k")
        k = cfg.get("top_k", 100)
        k = min(k, len(abs_deltas))
        threshold = abs_deltas.nlargest(k).min() if k > 0 else 0.0
        mask = abs_deltas >= threshold

    # Apply minimum effect size filter
    min_effect = cfg.get("min_effect_size", 0.0)
    if min_effect > 0:
        mask &= abs_deltas >= min_effect

    filtered = result_df[mask].copy()
    filtered["abs_delta"] = abs_deltas[mask]
    filtered["threshold_used"] = threshold
    filtered["delta_percentile"] = abs_deltas[mask].rank(pct=True) * 100
    filtered = filtered.sort_values("abs_delta", ascending=False).reset_index(drop=True)

    return filtered, threshold


def _adaptive_threshold(abs_deltas, cfg) -> tuple[float, pd.Series]:
    """Compute adaptive threshold using MAD, IQR, or z-score."""
    adapt_cfg = cfg.get("adaptive_threshold", {})
    adapt_method = adapt_cfg.get("method", "mad")

    if adapt_method == "mad":
        median = abs_deltas.median()
        mad = (abs_deltas - median).abs().median()
        threshold = median + adapt_cfg.get("n_mad", 2.0) * mad

    elif adapt_method == "iqr":
        q1, q3 = abs_deltas.quantile([0.25, 0.75])
        iqr = q3 - q1
        threshold = q3 + adapt_cfg.get("n_iqr", 1.5) * iqr

    elif adapt_method == "zscore":
        mean = abs_deltas.mean()
        std = abs_deltas.std()
        threshold = mean + adapt_cfg.get("n_std", 2.0) * std

    else:
        logger.warning(f"Unknown adaptive threshold method {adapt_method!r}, using MAD")
        median = abs_deltas.median()
        mad = (abs_deltas - median).abs().median()
        threshold = median + adapt_cfg.get("n_mad", 2.0) * mad

    return threshold, abs_deltas >= threshold


def _plot_track_distribution(
    result_df: pd.DataFrame,
    track_name: str,
    threshold: float,
    output_path: Path,
    *,
    dpi: int,
) -> None:
    """Plot distribution of variant effects for one track with threshold line."""
    delta_col = f"delta_{track_name}"
    if delta_col not in result_df.columns:
        return

    deltas = result_df[delta_col].values
    abs_deltas = np.abs(deltas)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.hist(deltas, bins=60, color="steelblue", edgecolor="none", alpha=0.85)
    ax.axvline(0, color="black", linewidth=1.0, linestyle="--", label="Zero")
    ax.set_xlabel(f"Δ prediction ({track_name})", fontsize=11)
    ax.set_ylabel("Number of variants", fontsize=11)
    ax.set_title(f"Signed effect distribution — {track_name}", fontsize=12)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.hist(abs_deltas, bins=60, color="coral", edgecolor="none", alpha=0.85)
    ax.axvline(threshold, color="red", linewidth=2.0, linestyle="-", label=f"Threshold = {threshold:.4f}")
    n_above = (abs_deltas >= threshold).sum()
    ax.set_xlabel(f"|Δ| prediction ({track_name})", fontsize=11)
    ax.set_ylabel("Number of variants", fontsize=11)
    ax.set_title(f"Absolute effect with threshold — {track_name}\n({n_above} variants selected)", fontsize=12)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _generate_plots(
    result_df,
    target_indices,
    target_names,
    ve_cfg,
    model,
    cfg,
    output_dir,
    device,
    species,
    input_length,
    seq_to_indices,
    PADDING_INDEX,
    Fasta,
) -> None:
    """Generate distribution histograms and top-N hit plots."""
    from regrex.interpretation import (
        extract_bigwig_values,
        load_enhancers_from_tsv,
        load_genes_from_gtf,
    )
    from regrex.interpretation.genomic.visualization import (
        load_ccres_from_bed,
        plot_variant_effect,
    )

    fasta = Fasta(ve_cfg.fasta_file)

    def _encode(seq_str: str) -> torch.Tensor:
        arr = seq_to_indices(seq_str).astype(np.int64)
        t = torch.from_numpy(arr)
        n = len(t)
        if n < input_length:
            t = torch.cat([t, torch.full((input_length - n,), PADDING_INDEX, dtype=t.dtype)])
        elif n > input_length:
            t = t[:input_length]
        return t

    plot_top_n = ve_cfg.get("plot_top_n", 10)
    mapped_gene_col = ve_cfg.get("mapped_gene_col", "MAPPED_GENE")
    model_bin_size = model.bin_size

    for tname in target_names:
        delta_col = f"delta_{tname}"
        if delta_col not in result_df.columns:
            continue

        safe_tname = sanitize_track_name(tname)

        # Distribution histogram
        _plot_histogram(result_df, delta_col, tname, safe_tname, output_dir, dpi=cfg.plot.dpi)

        # Top-N hit plots
        if plot_top_n > 0:
            _plot_top_hits(
                result_df,
                delta_col,
                tname,
                safe_tname,
                target_indices,
                target_names,
                ve_cfg,
                model,
                cfg,
                output_dir,
                device,
                species,
                input_length,
                model_bin_size,
                fasta,
                _encode,
                plot_top_n,
                mapped_gene_col,
                load_genes_from_gtf,
                extract_bigwig_values,
                load_ccres_from_bed,
                load_enhancers_from_tsv,
                plot_variant_effect,
            )


def _plot_histogram(result_df, delta_col, tname, safe_tname, output_dir, *, dpi: int) -> None:
    """Save distribution histogram for one track."""
    fig, ax = plt.subplots(figsize=(7, 4))
    deltas = result_df[delta_col].dropna().to_numpy()
    ax.hist(deltas, bins=60, color="steelblue", edgecolor="none", alpha=0.85)
    ax.axvline(0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xlabel(f"Δ prediction ({tname})", fontsize=12)
    ax.set_ylabel("Number of variants", fontsize=12)
    ax.set_title(f"SAD distribution — {tname}", fontsize=13)
    fig.tight_layout()
    hist_path = output_dir / f"variant_effects_histogram_{safe_tname}.png"
    fig.savefig(hist_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved histogram to {hist_path}")


def _plot_top_hits(
    result_df,
    delta_col,
    tname,
    safe_tname,
    target_indices,
    target_names,
    ve_cfg,
    model,
    cfg,
    output_dir,
    device,
    species,
    input_length,
    model_bin_size,
    fasta,
    encode_fn,
    plot_top_n,
    mapped_gene_col,
    load_genes_from_gtf,
    extract_bigwig_values,
    load_ccres_from_bed,
    load_enhancers_from_tsv,
    plot_variant_effect,
) -> None:
    """Generate top-N annotated WT vs ALT plots for one track."""
    top_rows = result_df.reindex(result_df[delta_col].abs().nlargest(plot_top_n).index)
    logger.info(f"Generating top-{plot_top_n} hit plots for {tname}")

    for rank, (_, hit) in enumerate(top_rows.iterrows(), start=1):
        chrom = str(hit["chrom"])
        try:
            pos = int(hit["pos"])
        except (ValueError, TypeError):
            continue
        alt_allele = str(hit["alt"])
        ref_base = str(hit["ref"])

        pos_0 = pos - 1
        half = input_length // 2
        chrom_len = len(fasta[chrom])
        window_start = max(0, pos_0 - half)
        window_end = window_start + input_length
        if window_end > chrom_len:
            window_end = chrom_len
            window_start = max(0, window_end - input_length)
        window_start = int(window_start)
        window_end = int(window_end)
        wt_str = str(fasta[chrom][window_start:window_end]).upper()
        var_in_window = pos_0 - window_start
        alt_str = wt_str[:var_in_window] + alt_allele + wt_str[var_in_window + 1 :]

        wt_t = encode_fn(wt_str).unsqueeze(0).to(device)
        alt_t = encode_fn(alt_str).unsqueeze(0).to(device)

        with torch.no_grad():
            both_out = model(torch.cat([wt_t, alt_t]))
            if isinstance(both_out, dict):
                both_out = both_out[species]
        ti = target_indices[target_names.index(tname)]
        wt_bins = both_out[0, :, ti].cpu().numpy()
        alt_bins = both_out[1, :, ti].cpu().numpy()

        n_input_bins = input_length // model_bin_size
        bin_size = max(1, input_length // len(wt_bins))

        # Genomic annotations
        genes = load_genes_from_gtf(ve_cfg.gtf_file, chrom, window_start, window_end) if ve_cfg.get("gtf_file") else []
        phylop_scores = (
            extract_bigwig_values(ve_cfg.phylop_file, chrom, window_start, window_end, n_input_bins, model_bin_size)
            if ve_cfg.get("phylop_file")
            else None
        )
        ccre_tracks_data = []
        if ve_cfg.get("ccre_file"):
            ccre_tracks_data.append(("cCREs", load_ccres_from_bed(ve_cfg.ccre_file, chrom, window_start, window_end)))
        if ve_cfg.get("ccre_file_immune"):
            ccre_tracks_data.append(
                ("cCREs\nImmune B/T", load_ccres_from_bed(ve_cfg.ccre_file_immune, chrom, window_start, window_end))
            )
        enhancers = (
            load_enhancers_from_tsv(ve_cfg.enhancer_file, chrom, window_start, window_end)
            if ve_cfg.get("enhancer_file")
            else []
        )

        gene = str(hit.get(mapped_gene_col, "")) if mapped_gene_col in hit.index else ""
        snp = str(hit.get("SNPS", f"{chrom}:{pos}"))

        pretty_tname = tname.replace("_", " ").strip()
        plot_title = f"{snp}  {ref_base}\u2192{alt_allele}\n\u0394 = {hit[delta_col]:+.4f}\n{pretty_tname}"
        if gene and gene.strip() and gene.strip() != ".":
            plot_title += f"\n[{gene}]"

        # Figure dimensions
        plot_start_custom = ve_cfg.get("plot_start", None)
        plot_end_custom = ve_cfg.get("plot_end", None)
        figsize_width_cfg = ve_cfg.get("figsize_width", None)
        if figsize_width_cfg is not None:
            figsize_width = figsize_width_cfg
        elif plot_start_custom is not None and plot_end_custom is not None:
            plot_width = plot_end_custom - plot_start_custom
            figsize_width = max(8, min(11.2, 11.2 * (plot_width / (window_end - window_start))))
        else:
            figsize_width = 11.2

        fig = plot_variant_effect(
            chrom=chrom,
            window_start=window_start,
            window_end=window_end,
            var_pos=var_in_window,
            ref_base=ref_base,
            alt_allele=alt_allele,
            wt_bins=wt_bins,
            alt_bins=alt_bins,
            bin_size=bin_size,
            model_bin_size=model_bin_size,
            title=plot_title,
            genes=genes or None,
            phylop_scores=phylop_scores,
            ccre_tracks=ccre_tracks_data or None,
            enhancers=enhancers or None,
            plot_start=plot_start_custom,
            plot_end=plot_end_custom,
            figsize_width=figsize_width,
        )
        safe_snp = snp.replace("/", "_").replace(":", "_")
        plot_path = output_dir / f"variant_effects_top{rank}_{safe_snp}_{safe_tname}.png"
        fig.savefig(plot_path, dpi=cfg.plot.dpi, bbox_inches="tight")
        plt.close(fig)

    logger.info(f"Saved top-{plot_top_n} hit plots for {tname}")
