"""Genomic region visualization task."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from regrex.data.inputs.base import BaseSequenceData
from regrex.inference_tasks._common import resolve_target_track
from regrex.models.base import BaseModel
from regrex.models.forward import forward_with_content_mask
from regrex.utils.crop_geometry import centered_window_start, clip_window_to_chromosome
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import CONTENT_MASK_CONTENT, CONTENT_MASK_FILL, PADDING_INDEX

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
        cfg: Full config with genomic region parameters in `method`.
        output_dir: Directory for saved outputs.
    """

    from regrex.interpretation import (
        deep_lift_shap,
        extract_bigwig_values,
        load_enhancers_from_tsv,
        load_genes_from_gtf,
        plot_genomic_region,
    )
    from regrex.interpretation.genomic.visualization import load_ccres_from_bed
    from regrex.utils.sequence_encoding import indices_to_onehot

    sequences = seq_data.integer_encoded
    meta = seq_data.metadata_df if seq_data.metadata_df is not None else pd.DataFrame()
    device = str(next(model.parameters()).device)

    region_cfg = cfg.method
    fasta_only = region_cfg.get("fasta_file") is not None and len(sequences) == 0

    # Load coordinates from TSV when running in fasta-only mode
    if fasta_only and meta.empty and cfg.data.get("file_path") not in (None, "???"):
        meta = pd.read_csv(cfg.data.file_path, sep=cfg.data.separator)
        if cfg.data.max_sequences is not None:
            meta = meta.head(cfg.data.max_sequences)
        logger.info("Loaded %d region coordinate(s) from %s", len(meta), cfg.data.file_path)

    n = _resolve_n_regions(region_cfg, fasta_only, meta, sequences)
    logger.info(f"Running genomic region visualization for {n} regions")

    for i in range(n):
        chrom, start, end = _resolve_coordinates(i, meta, region_cfg, model.input_length)
        logger.info(f"\nProcessing region {i + 1}: {chrom}:{start}-{end}")

        seq_tensor, content_mask, start, end = _load_sequence(region_cfg, chrom, start, end, model, seq_data, i, device)

        # Model prediction
        species = region_cfg.get("species", "human")
        with torch.no_grad():
            predictions = forward_with_content_mask(model, seq_tensor, content_mask=content_mask)
            if isinstance(predictions, dict):
                predictions = predictions[species]
            predictions = predictions.cpu().numpy()[0]  # (n_bins, n_targets)

        target_track = region_cfg.get("target_track", region_cfg.get("target_idx", 0))
        target_idx = resolve_target_track(target_track, model.target_names, species)
        pred_for_target = predictions[:, target_idx]

        model_bin_size = model.bin_size
        n_input_bins = (end - start) // model_bin_size
        chrom_length = _reference_chrom_length(region_cfg, chrom)

        # Target data from BigWig
        targets_full, cell_type, viz_cfg = _load_target_data(
            region_cfg, chrom, start, end, n_input_bins, model_bin_size, region_cfg.visualization, chrom_length
        )

        # Attributions
        attributions = _compute_attributions(
            region_cfg,
            seq_tensor,
            content_mask,
            model,
            target_idx,
            device,
            species,
            indices_to_onehot,
            deep_lift_shap,
            row=i,
        )

        # Annotations
        genes, enhancers, ccre_tracks, phylop_scores = _load_annotations(
            region_cfg,
            chrom,
            start,
            end,
            n_input_bins,
            model_bin_size,
            chrom_length,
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
            phylop_scores=phylop_scores,
            viz_cfg=viz_cfg,
            output_dir=output_dir,
            cell_type=cell_type,
            enhancers=enhancers,
            ccre_tracks=ccre_tracks,
            bin_size=cfg.model.get("bin_size", 128),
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


def _load_sequence(
    region_cfg, chrom, start, end, model, seq_data, i, device
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Load sequence from FASTA or pre-encoded tensor, with its content mask.

    Returns:
        Tuple of (sequence_tensor, content_mask, start, end) where start/end may be updated
        if the region was recentered to fit the model input length. Both tensors are
        ``(1, input_length)``. A FASTA window inside the chromosome is real genome
        throughout, so its mask is all content. A window that overhangs a chromosome end is
        not shifted: the missing flank is padding, marked as fill in the mask, and the target and
        PhyloP tracks read over the same window count it as zero signal. A track that records
        another length for the chromosome is on a different assembly and is rejected. A pre-encoded
        sequence keeps the mask its container recorded.

    Raises:
        ValueError: The FASTA window lies entirely outside the chromosome.
    """
    if region_cfg.get("fasta_file"):
        from pyfaidx import Fasta

        from regrex.utils.sequence_encoding import seq_to_indices

        region_len = end - start
        if region_len != model.input_length:
            start = centered_window_start(start, region_len, model.input_length)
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
        chrom_length = len(fasta[chrom])
        try:
            clipped_start, clipped_end, left_pad, right_pad = clip_window_to_chromosome(start, end, chrom_length)
        except ValueError as exc:
            msg = (
                f"Region window {chrom}:{start}-{end} lies outside the chromosome: {chrom} is {chrom_length} bp. "
                f"Choose coordinates between 0 and {chrom_length}."
            )
            logger.error(msg)
            raise ValueError(msg) from exc
        if left_pad or right_pad:
            logger.warning(
                "Window %s:%d-%d overhangs %s (%d bp); padding %d bp on the left and %d bp on the right as fill.",
                chrom,
                start,
                end,
                chrom,
                chrom_length,
                left_pad,
                right_pad,
            )
        content = slice(left_pad, left_pad + clipped_end - clipped_start)
        indices = np.full(end - start, PADDING_INDEX, dtype=np.int64)
        indices[content] = seq_to_indices(str(fasta[chrom][clipped_start:clipped_end]).upper())
        mask = np.full(end - start, CONTENT_MASK_FILL, dtype=bool)
        mask[content] = CONTENT_MASK_CONTENT
        seq_tensor = torch.from_numpy(indices).unsqueeze(0).to(device)  # (1, input_length)
        content_mask = torch.from_numpy(mask).unsqueeze(0).to(device)  # (1, input_length)
        return seq_tensor, content_mask, start, end
    return seq_data.integer_encoded[i : i + 1].to(device), seq_data.content_mask[i : i + 1].to(device), start, end


def _reference_chrom_length(region_cfg, chrom: str) -> int | None:
    """Length of `chrom` in the configured reference FASTA, or None when sequences are pre-encoded.

    Signal tracks are checked against it, and only a window known to overhang the reference
    chromosome is read past the end of a track.
    """
    if not region_cfg.get("fasta_file"):
        return None
    from pyfaidx import Fasta

    return len(Fasta(region_cfg.fasta_file)[chrom])


def _load_target_data(region_cfg, chrom, start, end, n_input_bins, model_bin_size, viz_cfg, chrom_length=None):
    """Load target BigWig data or return zeros."""
    from regrex.interpretation import extract_bigwig_values, extract_cell_type_from_bigwig

    bigwig_file = region_cfg.get("bigwig_file")
    if bigwig_file:
        logger.info(f"Loading target data from {bigwig_file}")
        targets_full = extract_bigwig_values(
            bigwig_file, chrom, start, end, n_input_bins, model_bin_size, chrom_length=chrom_length
        )
        cell_type = region_cfg.get("cell_type_name") or extract_cell_type_from_bigwig(bigwig_file)
    else:
        targets_full = np.zeros(n_input_bins)
        cell_type = region_cfg.get("cell_type_name") or None
        from omegaconf import OmegaConf

        viz_cfg = OmegaConf.merge(viz_cfg, {"show_target": False})

    return targets_full, cell_type, viz_cfg


def _compute_attributions(
    region_cfg, seq_tensor, content_mask, model, target_idx, device, species, indices_to_onehot, deep_lift_shap, *, row
):
    """Compute attribution scores if enabled; the content mask travels with the sequence.

    Regions are explained one at a time, so region ``row`` seeds its references with
    ``random_state + row``, as it would in one Python call over all regions.
    """
    if not region_cfg.get("compute_attributions", True):
        return None

    logger.info("Computing attribution scores...")
    random_state = region_cfg.get("random_state", 42)
    onehot = indices_to_onehot(seq_tensor).to(device)
    onehot_tangermeme = onehot.permute(0, 2, 1)

    attr_tensor = deep_lift_shap(
        model=model,
        X=onehot_tangermeme,
        target=target_idx,
        n_shuffles=region_cfg.get("n_shuffles", 10),
        batch_size=1,
        random_state=None if random_state is None else random_state + row,
        device=device,
        species=species,
        completeness=region_cfg.get("completeness", "report"),
        content_mask=content_mask,
    )
    return attr_tensor[0].abs().sum(dim=0).cpu().numpy()


def _load_annotations(
    region_cfg,
    chrom,
    start,
    end,
    n_input_bins,
    model_bin_size,
    chrom_length,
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

    phylop_scores = None
    if region_cfg.get("phylop_file"):
        logger.info(f"Loading PhyloP scores from {region_cfg.phylop_file}")
        phylop_scores = extract_bigwig_values(
            region_cfg.phylop_file, chrom, start, end, n_input_bins, model_bin_size, chrom_length=chrom_length
        )

    return genes, enhancers, ccre_tracks, phylop_scores
