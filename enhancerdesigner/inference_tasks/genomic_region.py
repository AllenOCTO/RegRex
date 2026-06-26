"""Genomic region visualization task."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from enhancerdesigner.data.base import BaseSequenceData
from enhancerdesigner.inference_tasks._common import resolve_target_track
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def run_genomic_region(
    model: BaseModel,
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    output_dir: Path,
) -> None:
    """Visualize model predictions with genomic annotations.

    Creates comprehensive multi-panel plots showing predictions, targets,
    attributions, genes, conservation, and regulatory elements for genomic regions.

    Args:
        model: Model implementing BaseModel.
        seq_data: BaseSequenceData carrying encoded sequences and optional metadata.
        cfg: Full inference config.
        output_dir: Directory for saved outputs.
    """

    from enhancerdesigner.interpretation import (
        deep_lift_shap,
        extract_bigwig_values,
        load_enhancers_from_tsv,
        load_genes_from_gtf,
        plot_genomic_region,
    )
    from enhancerdesigner.interpretation.genomic.visualization import load_ccres_from_bed
    from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

    sequences = seq_data.integer_encoded
    meta = seq_data.metadata_df if seq_data.metadata_df is not None else pd.DataFrame()
    device = str(next(model.parameters()).device)

    region_cfg = cfg.genomic_region
    fasta_only = region_cfg.get("fasta_file") is not None and len(sequences) == 0

    # Load coordinates from TSV when running in fasta-only mode.
    # Only attempt this when data.separator exists — its presence indicates
    # data.file_path is a tabular coordinate file, not a FASTA.
    if (
        fasta_only
        and meta.empty
        and cfg.data.get("file_path") not in (None, "???")
        and cfg.data.get("separator") is not None
    ):
        meta = pd.read_csv(cfg.data.file_path, sep=cfg.data.separator)
        if cfg.data.max_sequences is not None:
            meta = meta.head(cfg.data.max_sequences)
        logger.info("Loaded %d region coordinate(s) from %s", len(meta), cfg.data.file_path)

    n = _resolve_n_regions(region_cfg, fasta_only, meta, sequences)
    logger.info(f"Running genomic region visualization for {n} regions")

    for i in range(n):
        chrom, start, end = _resolve_coordinates(i, meta, region_cfg, model.input_length)
        logger.info(f"\nProcessing region {i + 1}: {chrom}:{start}-{end}")

        seq_tensor, start, end = _load_sequence(region_cfg, chrom, start, end, model, sequences, i, device)

        # Model prediction
        species = region_cfg.get("species", "human")
        with torch.no_grad():
            predictions = model(seq_tensor)
            if isinstance(predictions, dict):
                predictions = predictions[species]
            predictions = predictions.cpu().numpy()[0]  # (n_bins, n_targets)

        target_track = region_cfg.get("target_track", region_cfg.get("target_idx", 0))
        target_idx = resolve_target_track(target_track, model.target_names, species)
        pred_for_target = predictions[:, target_idx]

        model_bin_size = model.bin_size
        n_input_bins = (end - start) // model_bin_size

        # Target data from BigWig
        targets_full, cell_type, cfg = _load_target_data(
            region_cfg, chrom, start, end, n_input_bins, model_bin_size, cfg
        )

        # Attributions
        attributions = _compute_attributions(
            region_cfg, seq_tensor, model, target_idx, device, species, indices_to_onehot, deep_lift_shap
        )

        # Annotations
        genes, enhancers, ccre_tracks, bigwig_signals = _load_annotations(
            region_cfg,
            chrom,
            start,
            end,
            n_input_bins,
            model_bin_size,
            cell_type,
            load_genes_from_gtf,
            load_enhancers_from_tsv,
            load_ccres_from_bed,
            extract_bigwig_values,
        )

        # Visualization
        plot_genomic_region(
            chrom=chrom,
            start=start,
            end=end,
            predictions=pred_for_target,
            targets_full=targets_full,
            attributions=attributions,
            genes=genes,
            cfg=cfg,
            output_dir=output_dir,
            cell_type=cell_type,
            enhancers=enhancers,
            ccre_tracks=ccre_tracks,
            bigwig_signals=bigwig_signals,
        )

    logger.info("Completed genomic region visualization")


def _resolve_n_regions(region_cfg, fasta_only, meta, sequences) -> int:
    """Determine how many regions to process."""
    if fasta_only and not meta.empty:
        return min(region_cfg.get("n_regions", 1), len(meta))
    if fasta_only:
        return region_cfg.get("n_regions", 1)
    return min(region_cfg.get("n_regions", 1), len(sequences))


def _resolve_coordinates(i, meta, region_cfg, input_length) -> tuple[str, int, int]:
    """Resolve genomic coordinates from metadata or config."""
    row_avail = i < len(meta)
    row = meta.iloc[i] if row_avail else {}

    chrom = (row.get(region_cfg.chromosome_column) if row_avail else None) or region_cfg.get("chromosome")
    start_raw = row.get(region_cfg.start_column) if row_avail else None
    if start_raw is None:
        start_raw = region_cfg.get("start")
    start = int(start_raw) if start_raw is not None else 0
    end_raw = row.get(region_cfg.end_column) if row_avail else None
    if end_raw is None:
        end_raw = region_cfg.get("end")
    end = int(end_raw) if end_raw is not None else start + input_length

    return chrom, start, end


def _load_sequence(region_cfg, chrom, start, end, model, sequences, i, device) -> tuple[torch.Tensor, int, int]:
    """Load sequence from FASTA or pre-encoded tensor.

    Returns:
        Tuple of (sequence_tensor, start, end) where start/end may be updated
        if the region was recentered to fit the model input length.
    """
    if region_cfg.get("fasta_file"):
        from pyfaidx import Fasta

        from enhancerdesigner.utils.sequence_encoding import seq_to_indices

        region_len = end - start
        if region_len != model.input_length:
            centre = (start + end) // 2
            start = centre - model.input_length // 2
            end = start + model.input_length
            logger.info(
                "Region resized from %d bp to %d bp (model input_length); centred window: %s:%d-%d",
                region_len,
                model.input_length,
                chrom,
                start,
                end,
            )

        fasta = Fasta(region_cfg.fasta_file)
        sequence_str = str(fasta[chrom][start:end]).upper()
        return torch.from_numpy(seq_to_indices(sequence_str)).long().unsqueeze(0).to(device), start, end
    return sequences[i : i + 1].to(device), start, end


def _load_target_data(region_cfg, chrom, start, end, n_input_bins, model_bin_size, cfg):
    """Load target BigWig data or return zeros."""
    from enhancerdesigner.interpretation import extract_bigwig_values, extract_cell_type_from_bigwig

    bigwig_file = region_cfg.get("bigwig_file")
    if bigwig_file:
        logger.info(f"Loading target data from {bigwig_file}")
        targets_full = extract_bigwig_values(bigwig_file, chrom, start, end, n_input_bins, model_bin_size)
        cell_type = region_cfg.get("cell_type_name") or extract_cell_type_from_bigwig(bigwig_file)
    else:
        targets_full = np.zeros(n_input_bins)
        cell_type = region_cfg.get("cell_type_name") or None
        from omegaconf import OmegaConf

        viz_override = OmegaConf.create({"visualization": {"show_target": False}})
        cfg = OmegaConf.merge(cfg, {"genomic_region": viz_override})

    return targets_full, cell_type, cfg


def _compute_attributions(
    region_cfg, seq_tensor, model, target_idx, device, species, indices_to_onehot, deep_lift_shap
):
    """Compute attribution scores if enabled."""
    if not region_cfg.get("compute_attributions", True):
        return None

    logger.info("Computing attribution scores...")
    onehot = indices_to_onehot(seq_tensor).to(device)
    onehot_tangermeme = onehot.permute(0, 2, 1)

    attr_tensor = deep_lift_shap(
        model=model,
        X=onehot_tangermeme,
        target=target_idx,
        n_shuffles=region_cfg.get("n_shuffles", 10),
        batch_size=1,
        random_state=region_cfg.get("random_state", 42),
        device=device,
        species=species,
    )
    return attr_tensor[0].abs().sum(dim=0).cpu().numpy()


def _load_annotations(
    region_cfg,
    chrom,
    start,
    end,
    n_input_bins,
    model_bin_size,
    cell_type,
    load_genes_from_gtf,
    load_enhancers_from_tsv,
    load_ccres_from_bed,
    extract_bigwig_values,
):
    """Load all genomic annotations."""
    genes = []
    if region_cfg.get("gtf_file"):
        logger.info(f"Loading gene annotations from {region_cfg.gtf_file}")
        genes = load_genes_from_gtf(region_cfg.gtf_file, chrom, start, end)
        logger.info(f"Loaded {len(genes)} genes")

    enhancers = []
    if region_cfg.get("enhancer_file"):
        logger.info(f"Loading enhancers from {region_cfg.enhancer_file}")
        enhancers = load_enhancers_from_tsv(region_cfg.enhancer_file, chrom, start, end, cell_type)
        logger.info(f"Loaded {len(enhancers)} enhancers")

    ccre_tracks = []
    if region_cfg.get("ccre_file"):
        logger.info(f"Loading cCREs from {region_cfg.ccre_file}")
        elements = load_ccres_from_bed(region_cfg.ccre_file, chrom, start, end)
        logger.info(f"Loaded {len(elements)} cCREs")
        ccre_tracks.append(("cCREs", elements))
    if region_cfg.get("ccre_file_immune"):
        logger.info(f"Loading immune cCREs from {region_cfg.ccre_file_immune}")
        elements = load_ccres_from_bed(region_cfg.ccre_file_immune, chrom, start, end)
        logger.info(f"Loaded {len(elements)} immune cCREs")
        ccre_tracks.append(("cCREs\nImmune B/T", elements))

    bigwig_signals = []
    for sig_cfg in region_cfg.get("bigwig_signals") or []:
        file = sig_cfg.get("file")
        if not file:
            continue
        label = sig_cfg.get("label") or Path(file).stem
        color = sig_cfg.get("color") or "steelblue"
        logger.info(f"Loading custom signal '{label}' from {file}")
        values = extract_bigwig_values(file, chrom, start, end, n_input_bins, model_bin_size)
        bigwig_signals.append((label, values, color))

    return genes, enhancers, ccre_tracks, bigwig_signals
