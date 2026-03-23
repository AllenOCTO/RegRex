"""
Inference script: extract embeddings, contribution scores, and predictions
from a pretrained model given sequences in a tabular file.

Sequences are provided as nucleotide strings in a TSV/CSV column.  They are
integer-encoded and centre-padded (with padding index) to the model's
``input_length`` automatically.

Usage examples::

    # Embeddings with UMAP coloured by two metadata columns
    uv run python enhancerdesigner/inference.py \\
        model=enformer_pretrained \\
        data.file_path=my_enhancers.tsv \\
        data.sequence_column=enhancer_sequence \\
        data.metadata_columns=[class,primary_tcp] \\
        tasks=[embeddings] \\
        embeddings.layer=model.transformer \\
        embeddings.umap.color_by=[class,primary_tcp]

    # Contribution scores for the first 10 sequences
    uv run python enhancerdesigner/inference.py \\
        model=enformer_pretrained \\
        data.file_path=my_enhancers.tsv \\
        data.sequence_column=enhancer_sequence \\
        tasks=[contributions] \\
        contributions.n_sequences=10 contributions.method=saliency_map
"""

from pathlib import Path

import hydra
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import PADDING_INDEX, seq_to_indices

matplotlib.use("Agg")

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_sequences_from_tabular(cfg_data: DictConfig) -> pd.DataFrame:
    """Read a TSV/CSV file and validate the sequence column exists.

    Parameters
    ----------
    cfg_data
        The ``data`` sub-config (from ``conf/data/inference/*.yaml``).

    Returns
    -------
    DataFrame with at least the sequence column present.

    Raises
    ------
    ValueError
        If the sequence column is missing from the file.
    """
    df = pd.read_csv(cfg_data.file_path, sep=cfg_data.separator)
    if cfg_data.max_sequences is not None:
        df = df.head(cfg_data.max_sequences)

    seq_col = cfg_data.sequence_column
    if seq_col not in df.columns:
        raise ValueError(f"Column {seq_col!r} not found in {cfg_data.file_path}. Available columns: {list(df.columns)}")

    df = df.dropna(subset=[seq_col]).reset_index(drop=True)
    logger.info(f"Loaded {len(df)} sequences from {cfg_data.file_path}")
    return df


def encode_and_pad(sequences: list[str], target_length: int) -> torch.Tensor:
    """Integer-encode nucleotide strings and centre-pad to *target_length*.

    Sequences shorter than *target_length* are padded on both sides with
    :data:`~enhancerdesigner.utils.sequence_encoding.PADDING_INDEX`.
    Sequences longer than *target_length* are centre-cropped.

    Parameters
    ----------
    sequences
        List of DNA strings (ACGTN).
    target_length
        Desired output length (typically ``model.input_length``).

    Returns
    -------
    Integer-encoded tensor of shape ``(N, target_length)``.
    """
    encoded = []
    for seq in sequences:
        idx = seq_to_indices(seq)
        seq_len = len(idx)
        if seq_len >= target_length:
            start = (seq_len - target_length) // 2
            idx = idx[start : start + target_length]
        else:
            pad_total = target_length - seq_len
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            idx = np.concatenate(
                [
                    np.full(pad_left, PADDING_INDEX, dtype=idx.dtype),
                    idx,
                    np.full(pad_right, PADDING_INDEX, dtype=idx.dtype),
                ]
            )
        encoded.append(torch.from_numpy(idx.astype(np.int64)))
    return torch.stack(encoded)


# ---------------------------------------------------------------------------
# Embedding task
# ---------------------------------------------------------------------------


def run_embeddings(
    model: BaseModel,
    sequences: torch.Tensor,
    meta: pd.DataFrame,
    cfg: DictConfig,
    device: str,
    output_dir: Path,
) -> torch.Tensor:
    """Extract layer embeddings. Optionally run UMAP and save plots.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    sequences
        Integer-encoded sequences ``(N, L)``.
    meta
        Metadata DataFrame aligned with *sequences*.
    cfg
        Full inference config.
    device
        Torch device string.
    output_dir
        Directory for saved outputs.

    Returns
    -------
    Embedding tensor ``(N, D)``.
    """
    from enhancerdesigner.interpretation import extract_layer_embeddings

    emb_cfg = cfg.embeddings
    species_col = cfg.data.get("species_column")
    default_species = cfg.get("species")

    if species_col and species_col in meta.columns:
        embeddings = _extract_per_species(model, sequences, meta, species_col, emb_cfg, device)
    else:
        embeddings = extract_layer_embeddings(
            model,
            sequences.to(device),
            layer_name=emb_cfg.layer,
            species=default_species,
            batch_size=emb_cfg.batch_size,
        )
        if embeddings.ndim == 3:
            embeddings = embeddings.mean(dim=1)
        embeddings = embeddings.cpu()

    logger.info(f"Embedding matrix: {embeddings.shape}")

    if cfg.save_embeddings:
        torch.save(embeddings, output_dir / "embeddings.pt")
        logger.info(f"Saved embeddings to {output_dir / 'embeddings.pt'}")

    # UMAP
    if emb_cfg.umap.enabled and len(meta) >= emb_cfg.umap.n_neighbors:
        from umap import UMAP

        reducer = UMAP(
            n_components=2,
            random_state=cfg.seed,
            n_neighbors=emb_cfg.umap.n_neighbors,
            min_dist=emb_cfg.umap.min_dist,
        )
        coords = reducer.fit_transform(embeddings.numpy())
        meta["UMAP1"] = coords[:, 0]
        meta["UMAP2"] = coords[:, 1]

        color_cols = [c for c in (emb_cfg.umap.color_by or []) if c in meta.columns]
        if color_cols:
            _plot_umap(meta, color_cols, output_dir)
    elif emb_cfg.umap.enabled:
        logger.warning(f"Skipping UMAP: only {len(meta)} sequences but n_neighbors={emb_cfg.umap.n_neighbors}")

    meta.to_csv(output_dir / "metadata_with_embeddings.tsv", sep="\t", index=False)
    return embeddings


def _extract_per_species(
    model: BaseModel,
    sequences: torch.Tensor,
    meta: pd.DataFrame,
    species_col: str,
    emb_cfg: DictConfig,
    device: str,
) -> torch.Tensor:
    """Extract embeddings separately per species head."""
    from enhancerdesigner.interpretation import extract_layer_embeddings

    embeddings: torch.Tensor | None = None

    for species_val in meta[species_col].unique():
        mask = meta[species_col] == species_val
        species_seqs = sequences[mask.values]
        logger.info(f"  {species_val}: {len(species_seqs)} sequences")
        emb = extract_layer_embeddings(
            model,
            species_seqs.to(device),
            layer_name=emb_cfg.layer,
            species=species_val,
            batch_size=emb_cfg.batch_size,
        )
        if emb.ndim == 3:
            emb = emb.mean(dim=1)
        emb = emb.cpu()
        if embeddings is None:
            embeddings = torch.zeros(len(meta), emb.shape[-1])
        embeddings[mask.values] = emb

    assert embeddings is not None, "No species found — metadata is empty"
    return embeddings


def _plot_umap(
    meta: pd.DataFrame,
    color_cols: list[str],
    output_dir: Path,
) -> None:
    """Save a UMAP scatter plot with one panel per colour column."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    fig, axes = plt.subplots(1, len(color_cols), figsize=(7 * len(color_cols), 6))
    if len(color_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, color_cols, strict=True):
        n_unique = meta[col].nunique()
        palette = "tab20" if n_unique > 10 else "Set2"
        sns.scatterplot(
            data=meta,
            x="UMAP1",
            y="UMAP2",
            hue=col,
            ax=ax,
            s=15,
            alpha=0.7,
            edgecolor="none",
            palette=palette,
        )
        ax.set_title(f"Coloured by {col}")
        ax.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            frameon=False,
            markerscale=2,
            fontsize=9,
        )
    plt.tight_layout()
    fig.savefig(output_dir / "umap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved UMAP plot to {output_dir / 'umap.png'}")


# ---------------------------------------------------------------------------
# Contribution scores task
# ---------------------------------------------------------------------------


def run_contributions(
    model: BaseModel,
    sequences: torch.Tensor,
    meta: pd.DataFrame,
    cfg: DictConfig,
    device: str,
    output_dir: Path,
) -> None:
    """Compute and plot contribution scores for the first N sequences.
    
    Supports both gradient-based methods (model-agnostic) and tangermeme-based
    methods (optimized for Enformer). The backend is selected via 
    ``contributions.backend`` config.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    sequences
        Integer-encoded sequences ``(N, L)``.
    meta
        Metadata DataFrame aligned with *sequences*.
    cfg
        Full inference config.
    device
        Torch device string.
    output_dir
        Directory for saved outputs.
    """
    from enhancerdesigner.utils.visualize_contributions import (
        plot_contribution_scores,
    )
    from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

    cont_cfg = cfg.contributions
    backend = cont_cfg.get("backend", "gradient")
    n = min(cont_cfg.n_sequences, len(sequences))
    species_col = cfg.data.get("species_column")
    default_species = cfg.get("species")
    seq_col = cfg.data.sequence_column
    input_len = sequences.shape[1]

    logger.info(f"Computing contributions using {backend} backend")

    for i in range(n):
        row = meta.iloc[i]
        species = row[species_col] if species_col and species_col in meta.columns else default_species
        seq_tensor = sequences[i : i + 1].to(device)

        if backend == "tangermeme":
            # Use tangermeme backend (deep_lift_shap)
            from enhancerdesigner.interpretation import deep_lift_shap
            
            # Convert to one-hot for tangermeme (batch, 4, length)
            onehot = indices_to_onehot(seq_tensor).to(device)  # (1, length, 4)
            onehot = onehot.permute(0, 2, 1)  # (1, 4, length)
            
            # Compute attributions
            attributions = deep_lift_shap(
                model=model,
                X=onehot,
                target=cont_cfg.target_idx,
                n_shuffles=cont_cfg.get("n_shuffles", 10),
                batch_size=cont_cfg.get("batch_size", 1),
                random_state=cont_cfg.get("random_state", 42),
                device=device,
            )
            # Convert from (1, 4, length) to (1, 1, length, 4) for compatibility
            scores_tensor = attributions.permute(0, 2, 1).unsqueeze(1)
        else:
            # Use gradient-based backend
            from enhancerdesigner.interpretation import contribution_scores
            
            scores_tensor, _onehot = contribution_scores(
                model,
                seq_tensor,
                target_idx=cont_cfg.target_idx,
                method=cont_cfg.method,
                species=species,
            )
        
        scores_np = scores_tensor[0, 0].detach().cpu().numpy()  # (L, 4)
        seq_np = sequences[i].numpy()  # (L,)

        # Crop to the actual sequence region (non-padding)
        raw_len = len(str(row[seq_col]))
        pad_total = input_len - raw_len
        left_pad = max(pad_total // 2, 0)
        scores_crop = scores_np[left_pad : left_pad + raw_len]
        seq_crop = seq_np[left_pad : left_pad + raw_len]

        # Build a descriptive title from metadata columns
        title_parts = [str(i)]
        for col in cfg.data.metadata_columns or []:
            if col in meta.columns and col != seq_col:
                title_parts.append(f"{col}={row[col]}")
        title = "  |  ".join(title_parts)

        fig = plot_contribution_scores(scores_crop, seq_crop, style=cont_cfg.style, title=title)
        fig.savefig(output_dir / f"contributions_{i}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    logger.info(f"Saved {n} contribution plots to {output_dir}")


# ---------------------------------------------------------------------------
# Seqlets analysis task
# ---------------------------------------------------------------------------


def run_seqlets(
    model: BaseModel,
    sequences: torch.Tensor,
    meta: pd.DataFrame,
    cfg: DictConfig,
    device: str,
    output_dir: Path,
) -> None:
    """Discover and annotate important sequence patterns (seqlets).
    
    Computes attributions using deep_lift_shap, then identifies seqlets
    (important sequence patterns) and optionally annotates them with known motifs.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    sequences
        Integer-encoded sequences ``(N, L)``.
    meta
        Metadata DataFrame aligned with *sequences*.
    cfg
        Full inference config.
    device
        Torch device string.
    output_dir
        Directory for saved outputs.
    """
    from enhancerdesigner.interpretation import deep_lift_shap, analyze_seqlets
    from enhancerdesigner.utils.sequence_encoding import indices_to_onehot
    from tangermeme.plot import plot_logo

    seqlets_cfg = cfg.seqlets
    n = min(seqlets_cfg.get("n_sequences", len(sequences)), len(sequences))
    species_col = cfg.data.get("species_column")
    default_species = cfg.get("species")
    
    logger.info(f"Running seqlets analysis on {n} sequences")
    
    # Process sequences
    seq_subset = sequences[:n].to(device)
    
    # Convert to one-hot (batch, 4, length)
    onehot = indices_to_onehot(seq_subset).to(device)  # (n, length, 4)
    onehot_tangermeme = onehot.permute(0, 2, 1)  # (n, 4, length)
    
    # Compute attributions
    logger.info("Computing attributions with deep_lift_shap...")
    attributions = deep_lift_shap(
        model=model,
        X=onehot_tangermeme,
        target=seqlets_cfg.get("target_idx", 0),
        n_shuffles=seqlets_cfg.get("n_shuffles", 10),
        batch_size=seqlets_cfg.get("batch_size", 1),
        random_state=seqlets_cfg.get("random_state", 42),
        device=device,
    )
    
    # Analyze seqlets
    logger.info("Analyzing seqlets...")
    X_seq = onehot  # (n, length, 4)
    X_attr = attributions.permute(0, 2, 1)  # (n, length, 4) 
    
    motifs_file = seqlets_cfg.get("motifs_file")
    seqlets_df, motif_idxs, motif_pvalues = analyze_seqlets(
        X_seq.cpu(), X_attr.cpu(), motifs_file
    )
    
    logger.info(f"Found {len(seqlets_df)} seqlets")
    
    # Save seqlets dataframe
    seqlets_df.to_csv(output_dir / "seqlets.csv", index=False)
    logger.info(f"Saved seqlets to {output_dir / 'seqlets.csv'}")
    
    # Visualize top seqlets
    if seqlets_cfg.get("visualize", True) and len(seqlets_df) > 0:
        top_n = min(seqlets_cfg.get("plot_top_n", 5), len(seqlets_df))
        logger.info(f"Creating visualizations for top {top_n} seqlets...")
        
        for idx in range(top_n):
            row = seqlets_df.iloc[idx]
            start = int(row['start'])
            end = int(row['end'])
            
            # Extract attribution region
            fig, ax = plt.subplots(figsize=(10, 3))
            plot_logo(
                attributions[0].cpu().numpy(),
                ax=ax,
                start=start,
                end=end
            )
            ax.set_xlabel("Position")
            ax.set_ylabel("Attribution Score")
            ax.set_title(f"Seqlet {idx+1}: Position {start}-{end}")
            plt.tight_layout()
            fig.savefig(output_dir / f"seqlet_{idx+1}.png", dpi=150, bbox_inches='tight')
            plt.close(fig)
        
        logger.info(f"Saved {top_n} seqlet visualizations to {output_dir}")


# ---------------------------------------------------------------------------
# Genomic region visualization task
# ---------------------------------------------------------------------------


def run_genomic_region(
    model: BaseModel,
    sequences: torch.Tensor,
    meta: pd.DataFrame,
    cfg: DictConfig,
    device: str,
    output_dir: Path,
) -> None:
    """Visualize model predictions with genomic annotations.
    
    Creates comprehensive multi-panel plots showing predictions, targets,
    attributions, genes, conservation, and regulatory elements for genomic regions.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    sequences
        Integer-encoded sequences ``(N, L)``.
    meta
        Metadata DataFrame aligned with *sequences*.
    cfg
        Full inference config.
    device
        Torch device string.
    output_dir
        Directory for saved outputs.
    """
    from enhancerdesigner.interpretation import (
        deep_lift_shap,
        load_genes_from_gtf,
        load_enhancers_from_tsv,
        extract_bigwig_values,
        extract_cell_type_from_bigwig,
        plot_genomic_region,
    )
    from enhancerdesigner.utils.sequence_encoding import indices_to_onehot
    from pyfaidx import Fasta
    
    region_cfg = cfg.genomic_region
    n = min(region_cfg.get("n_regions", 1), len(sequences))
    
    logger.info(f"Running genomic region visualization for {n} regions")
    
    for i in range(n):
        row = meta.iloc[i]
        
        # Get genomic coordinates from metadata
        chrom = row.get(region_cfg.chromosome_column, region_cfg.get("chromosome"))
        start = int(row.get(region_cfg.start_column, region_cfg.get("start", 0)))
        end = int(row.get(region_cfg.end_column, start + model.input_length))
        
        logger.info(f"\nProcessing region {i+1}: {chrom}:{start}-{end}")
        
        # Load sequence from FASTA if provided
        if region_cfg.get("fasta_file"):
            fasta = Fasta(region_cfg.fasta_file)
            sequence_str = str(fasta[chrom][start:end]).upper()
            from enhancerdesigner.utils.sequence_encoding import seq_to_indices
            seq_tensor = torch.from_numpy(seq_to_indices(sequence_str)).unsqueeze(0).to(device)
        else:
            seq_tensor = sequences[i:i+1].to(device)
        
        # Run model prediction
        logger.info("Running model prediction...")
        with torch.no_grad():
            predictions = model(seq_tensor)
            if isinstance(predictions, dict):
                species = region_cfg.get("species", "human")
                predictions = predictions[species]
            predictions = predictions.cpu().numpy()[0]  # (n_bins, n_targets)
        
        target_idx = region_cfg.get("target_idx", 0)
        pred_for_target = predictions[:, target_idx]
        
        # Load target data from BigWig
        bigwig_file = region_cfg.get("bigwig_file")
        if bigwig_file:
            logger.info(f"Loading target data from {bigwig_file}")
            model_bin_size = cfg.model.get("bin_size", 128)
            n_input_bins = (end - start) // model_bin_size
            
            targets_full = extract_bigwig_values(
                bigwig_file, chrom, start, end,
                n_input_bins, model_bin_size
            )
            cell_type = extract_cell_type_from_bigwig(bigwig_file)
        else:
            targets_full = np.zeros_like(pred_for_target)
            cell_type = None
        
        # Compute attributions if enabled
        attributions = None
        if region_cfg.get("compute_attributions", True):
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
            )
            # Aggregate across nucleotides
            attributions = attr_tensor[0].abs().sum(dim=0).cpu().numpy()
        
        # Load genomic annotations
        genes = []
        if region_cfg.get("gtf_file"):
            logger.info(f"Loading gene annotations from {region_cfg.gtf_file}")
            genes = load_genes_from_gtf(region_cfg.gtf_file, chrom, start, end)
            logger.info(f"Loaded {len(genes)} genes")
        
        enhancers = []
        if region_cfg.get("enhancer_file"):
            logger.info(f"Loading enhancers from {region_cfg.enhancer_file}")
            enhancers = load_enhancers_from_tsv(
                region_cfg.enhancer_file, chrom, start, end, cell_type
            )
            logger.info(f"Loaded {len(enhancers)} enhancers")
        
        phylop_scores = None
        if region_cfg.get("phylop_file"):
            logger.info(f"Loading PhyloP scores from {region_cfg.phylop_file}")
            phylop_scores = extract_bigwig_values(
                region_cfg.phylop_file, chrom, start, end,
                n_input_bins, model_bin_size
            )
        
        # Create visualization
        logger.info("Creating genomic region plot...")
        plot_genomic_region(
            chrom=chrom,
            start=start,
            end=end,
            predictions=pred_for_target,
            targets_full=targets_full,
            attributions=attributions,
            genes=genes,
            phylop_scores=phylop_scores,
            cfg=cfg,
            output_dir=output_dir,
            cell_type=cell_type,
            enhancers=enhancers,
        )
    
    logger.info(f"Completed genomic region visualization")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


@hydra.main(version_base=None, config_path="../conf", config_name="config_inference")
def main(cfg: DictConfig) -> None:
    """Run inference tasks on sequences from a tabular file."""
    logger.info("Configuration:\n%s", OmegaConf.to_yaml(cfg))

    torch.manual_seed(cfg.seed)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    # Resolve device
    if cfg.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = cfg.device
    logger.info(f"Device: {device}")

    # Load model
    logger.info("Loading model...")
    model = hydra.utils.instantiate(cfg.model)
    model.to(device)
    model.eval()
    logger.info(f"Model: {type(model).__name__}, input_length={model.input_length}")

    # Load and encode sequences
    meta = load_sequences_from_tabular(cfg.data)
    sequences = encode_and_pad(
        meta[cfg.data.sequence_column].tolist(),
        model.input_length,
    )
    logger.info(f"Encoded {len(sequences)} sequences, shape {sequences.shape}")

    # Run tasks
    for task in cfg.tasks:
        logger.info(f"Running task: {task}")
        if task == "embeddings":
            run_embeddings(model, sequences, meta, cfg, device, output_dir)
        elif task == "contributions":
            run_contributions(model, sequences, meta, cfg, device, output_dir)
        elif task == "seqlets":
            run_seqlets(model, sequences, meta, cfg, device, output_dir)
        elif task == "genomic_region":
            run_genomic_region(model, sequences, meta, cfg, device, output_dir)
        else:
            logger.warning(f"Unknown task: {task!r}, skipping")

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
