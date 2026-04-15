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

import warnings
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
from tqdm import tqdm

# Suppress noisy runtime warnings from numpy/torch/tangermeme internals.
#warnings.filterwarnings("ignore", category=RuntimeWarning)
#warnings.filterwarnings("ignore", category=UserWarning)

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


def load_sequences_from_zarr(cfg_data: DictConfig) -> tuple[torch.Tensor, pd.DataFrame]:
    """Load pre-built full-length genome windows from a zarr dataset.

    Uses :class:`~enhancerdesigner.data.zarr_dataset.SingleSpecieDataset` with
    chromosome-based splitting to load sequences from the requested split
    (default: ``test``).

    Parameters
    ----------
    cfg_data
        The ``data`` sub-config (``conf/data/inference/zarr.yaml``).

    Returns
    -------
    Tuple of:
    - Integer-encoded sequences ``(N, L)`` — dtype int64, ready for the model.
    - Metadata DataFrame with genomic coordinates (chrom / start / end) when
      the coords parquet exists next to the zarr root, otherwise a minimal
      DataFrame with zarr indices.
    """
    from pathlib import Path as _Path

    from enhancerdesigner.data.zarr_dataset import SingleSpecieDataset

    split = cfg_data.get("split", "test")
    species = cfg_data.get("species", "Homo_sapiens")
    max_sequences = cfg_data.get("max_sequences")

    chroms_key = f"{split}_chroms"
    chroms = list(cfg_data.get(chroms_key, []))
    if not chroms:
        raise ValueError(
            f"No chromosomes specified for split '{split}'. "
            f"Set data.{chroms_key}=[chr1,chr3,chr6] (or use data=inference/zarr)."
        )

    split_config = {"method": "chromosome", chroms_key: chroms}

    dataset = SingleSpecieDataset(
        zarr_root=cfg_data.zarr_root,
        split=split,
        species=species,
        split_config=split_config,
        verify_on_init=False,
    )

    # Shuffle so that capping with max_sequences gives a representative sample
    # across all chromosomes rather than just the first windows of the first chrom.
    rng = np.random.default_rng(cfg_data.get("seed", 42))
    rng.shuffle(dataset.indices)

    if max_sequences is not None:
        dataset.indices = dataset.indices[: int(max_sequences)]

    logger.info(
        f"Loading {len(dataset)} sequences from zarr "
        f"(split={split}, chroms={chroms})"
    )

    sequences = torch.stack(
        [dataset[i]["seq"] for i in tqdm(range(len(dataset)), desc="Loading sequences", unit="seq")]
    )

    # Build metadata from the coords parquet that lives alongside the zarr root.
    tables_dir = _Path(cfg_data.zarr_root).parent / "tables"
    coords_path = tables_dir / f"{species}_coords.parquet"
    if coords_path.exists():
        coords_df = pd.read_parquet(coords_path)
        meta = coords_df.iloc[dataset.indices].reset_index(drop=True)
    else:
        meta = pd.DataFrame({"zarr_index": dataset.indices})

    return sequences, meta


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
    from enhancerdesigner.utils.sequence_encoding import indices_to_onehot
    from enhancerdesigner.utils.visualize_contributions import (
        plot_contribution_scores,
    )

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
    from tangermeme.plot import plot_logo

    from enhancerdesigner.interpretation import analyze_seqlets, deep_lift_shap
    from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

    seqlets_cfg = cfg.seqlets
    n = min(seqlets_cfg.get("n_sequences", len(sequences)), len(sequences))
    species_col = cfg.data.get("species_column")
    default_species = cfg.get("species")

    target_idx = seqlets_cfg.get("target_idx", 0)
    target_names = getattr(model, "target_names", None)
    if target_names is not None and isinstance(target_names, (list, tuple)) and target_idx < len(target_names):
        target_name = target_names[target_idx]
    else:
        target_name = str(target_idx)

    logger.info(f"Running seqlets analysis on {n} sequences (target {target_idx}: {target_name})")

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
        target=target_idx,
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
    method = seqlets_cfg.get("method", "recursive")
    logger.info(f"Using seqlet calling method: {method}")
    seqlets_df, motif_idxs, motif_pvalues = analyze_seqlets(
        X_seq.cpu(),
        X_attr.cpu(),
        motifs_file,
        method=method,
        additional_flanks=seqlets_cfg.get("additional_flanks", 0),
        threshold=seqlets_cfg.get("threshold", 0.01),
        min_seqlet_len=seqlets_cfg.get("min_seqlet_len", 4),
        max_seqlet_len=seqlets_cfg.get("max_seqlet_len", 25),
        window_size=seqlets_cfg.get("window_size", 21),
        flank=seqlets_cfg.get("flank", 10),
    )

    logger.info(f"Found {len(seqlets_df)} seqlets")

    # Annotate with target info
    seqlets_df.insert(0, "target_idx", target_idx)
    seqlets_df.insert(1, "target_name", target_name)

    # Save seqlets dataframe
    seqlets_df.to_csv(output_dir / "seqlets.csv", index=False)
    logger.info(f"Saved seqlets to {output_dir / 'seqlets.csv'}")

    # Visualize top seqlets by most frequent JASPAR motif
    if seqlets_cfg.get("visualize", True) and len(seqlets_df) > 0:
        top_n = seqlets_cfg.get("plot_top_n", 10)

        annotated = (
            seqlets_df[seqlets_df["motif_name"].notna() & (seqlets_df["motif_name"] != "")]
            if "motif_name" in seqlets_df.columns
            else pd.DataFrame()
        )
        if len(annotated) > 0:
            # Count occurrences per motif and take top_n most frequent
            motif_counts = annotated["motif_name"].value_counts()
            top_motifs = motif_counts.head(top_n)
            logger.info(f"Creating visualizations for top {len(top_motifs)} most frequent JASPAR motifs...")

            for rank, (motif_name, count) in enumerate(top_motifs.items(), start=1):
                # Pick the highest-attribution seqlet for this motif as the representative
                motif_rows = annotated[annotated["motif_name"] == motif_name]
                row = motif_rows.loc[motif_rows["attribution"].abs().idxmax()]
                start = int(row["start"])
                end = int(row["end"])
                example_idx = int(row["example_idx"])

                fig, ax = plt.subplots(figsize=(10, 3))
                plot_logo(attributions[example_idx].cpu().numpy(), ax=ax, start=start, end=end)
                ax.set_xlabel("Position")
                ax.set_ylabel("Attribution Score")
                ax.set_title(
                    f"#{rank} {motif_name}  (n={count})  [{target_name}]\n"
                    f"seq={example_idx}, pos={start}-{end}, score={row['attribution']:.3f}"
                )
                plt.tight_layout()
                safe_target = target_name.replace(' ', '_')
                fig.savefig(output_dir / f"seqlet_{rank}_{motif_name.replace(' ', '_')}_{safe_target}.png", dpi=150, bbox_inches="tight")
                plt.close(fig)

            logger.info(f"Saved {len(top_motifs)} motif seqlet visualizations to {output_dir}")
        else:
            # Fall back to top seqlets by attribution if no motif annotations present
            logger.info("No JASPAR-annotated seqlets found; falling back to top seqlets by attribution score.")
            seqlets_sorted = seqlets_df.sort_values("attribution", ascending=False).reset_index(drop=True)
            n = min(top_n, len(seqlets_sorted))
            for idx in range(n):
                row = seqlets_sorted.iloc[idx]
                start = int(row["start"])
                end = int(row["end"])
                example_idx = int(row["example_idx"])

                fig, ax = plt.subplots(figsize=(10, 3))
                plot_logo(attributions[example_idx].cpu().numpy(), ax=ax, start=start, end=end)
                ax.set_xlabel("Position")
                ax.set_ylabel("Attribution Score")
                ax.set_title(f"Seqlet {idx + 1}: seq={example_idx}, pos={start}-{end}, score={row['attribution']:.3f}  [{target_name}]")
                plt.tight_layout()
                safe_target = target_name.replace(' ', '_')
                fig.savefig(output_dir / f"seqlet_{idx + 1}_{safe_target}.png", dpi=150, bbox_inches="tight")
                plt.close(fig)

            logger.info(f"Saved {n} seqlet visualizations to {output_dir}")


# ---------------------------------------------------------------------------
# Variant effects task — helper utilities
# ---------------------------------------------------------------------------


def _parse_risk_allele(risk_allele_str: str) -> str | None:
    """Extract the risk allele from a GWAS Catalog ``STRONGEST SNP-RISK ALLELE`` value.

    GWAS Catalog encodes risk alleles as ``rs<ID>-<ALLELE>`` (e.g. ``rs805297-A``).
    The allele is everything after the last ``-``.

    Returns
    -------
    Uppercase allele string, or ``None`` when the allele is missing, ambiguous
    (``?``), or contains non-ACGT characters.
    """
    if not isinstance(risk_allele_str, str):
        return None
    parts = risk_allele_str.strip().rsplit("-", 1)
    if len(parts) != 2:
        return None
    allele = parts[1].upper().strip()
    if not allele or allele in ("?", "NR", "NA", "N/A", "."):
        return None
    if not all(c in "ACGT" for c in allele):
        return None
    return allele


def _normalise_chrom(chrom: str, fasta_keys: set) -> str | None:
    """Return the FASTA key matching *chrom*, tolerating chr-prefix differences.

    Tries *chrom* as-is, with a ``chr`` prefix added, and with a ``chr`` prefix
    removed.  Returns ``None`` when no match is found.
    """
    candidates = [chrom, f"chr{chrom}"]
    if chrom.lower().startswith("chr"):
        candidates.append(chrom[3:])
    for candidate in candidates:
        if candidate in fasta_keys:
            return candidate
    return None


# ---------------------------------------------------------------------------
# Variant effects task
# ---------------------------------------------------------------------------


def run_variant_effects(
    model: BaseModel,
    sequences: torch.Tensor,
    meta: pd.DataFrame,
    cfg: DictConfig,
    device: str,
    output_dir: Path,
) -> None:
    """Compute predicted effect of SNPs from a GWAS Catalog TSV on model output.

    For each variant, a reference genome window of ``model.input_length`` bp is
    centred on the variant position.  The wild-type (WT) and alternative (ALT)
    sequences are run through the model and the delta (ALT − WT) is reported per
    requested target track.  Only SNPs are supported; indels are skipped with a
    warning.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    sequences
        Not used; kept for consistent task signature.
    meta
        Not used; kept for consistent task signature.
    cfg
        Full inference config.
    device
        Torch device string.
    output_dir
        Directory for saved outputs.
    """
    from pyfaidx import Fasta

    from enhancerdesigner.utils.sequence_encoding import seq_to_indices

    ve_cfg = cfg.variant_effects

    # --- Load GWAS Catalog TSV ---
    sep = ve_cfg.get("separator", "\t")
    df = pd.read_csv(ve_cfg.gwas_file, sep=sep)
    max_variants = ve_cfg.get("max_variants")
    if max_variants is not None:
        df = df.head(int(max_variants))
    logger.info(f"Loaded {len(df)} variants from {ve_cfg.gwas_file}")

    # Column names — default to GWAS Catalog headers
    chr_col = ve_cfg.get("chr_col", "CHR_ID")
    pos_col = ve_cfg.get("pos_col", "CHR_POS")
    allele_col = ve_cfg.get("allele_col", "STRONGEST SNP-RISK ALLELE")
    for col in [chr_col, pos_col, allele_col]:
        if col not in df.columns:
            raise ValueError(
                f"Required column {col!r} not found in GWAS file. "
                f"Available columns: {list(df.columns)}"
            )

    # --- Target indices ---
    target_idx_cfg = ve_cfg.get("target_idx", 0)
    target_indices = [target_idx_cfg] if isinstance(target_idx_cfg, int) else list(target_idx_cfg)
    target_names = [model.target_names[i] for i in target_indices]

    # --- Open FASTA ---
    fasta = Fasta(ve_cfg.fasta_file)
    fasta_keys = set(fasta.keys())
    species = cfg.get("species")
    input_length = model.input_length
    batch_size = ve_cfg.get("batch_size", 32)

    model.eval()

    results: list[dict] = []
    skipped = 0

    # Batch accumulators
    wt_batch: list[torch.Tensor] = []
    alt_batch: list[torch.Tensor] = []
    row_batch: list[dict] = []

    def _flush() -> None:
        n = len(wt_batch)
        if n == 0:
            return
        all_seqs = torch.stack(wt_batch + alt_batch).to(device)  # (2n, L)
        with torch.no_grad():
            out = model(all_seqs)
            if isinstance(out, dict):
                out = out[species]
        out_summed = out.sum(dim=1)  # (2n, tracks)
        wt_out = out_summed[:n]
        alt_out = out_summed[n:]
        delta = (alt_out - wt_out).cpu().numpy()  # (n, tracks)
        for row_dict, delta_row in zip(row_batch, delta):
            record = dict(row_dict)
            record["target_idx"] = target_indices[0] if len(target_indices) == 1 else str(target_indices)
            record["target_name"] = target_names[0] if len(target_names) == 1 else ",".join(target_names)
            for ti, tname in zip(target_indices, target_names):
                record[f"delta_{tname}"] = float(delta_row[ti])
            results.append(record)
        wt_batch.clear()
        alt_batch.clear()
        row_batch.clear()

    def _encode(seq_str: str) -> torch.Tensor:
        arr = seq_to_indices(seq_str).astype(np.int64)
        t = torch.from_numpy(arr)
        length = len(t)
        if length < input_length:
            pad = input_length - length
            t = torch.cat([t, torch.full((pad,), PADDING_INDEX, dtype=t.dtype)])
        elif length > input_length:
            t = t[:input_length]
        return t

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing variants"):
        # Chromosome
        chrom_raw = str(row[chr_col]).strip()
        chrom = _normalise_chrom(chrom_raw, fasta_keys)
        if chrom is None:
            logger.warning(f"Chromosome {chrom_raw!r} not found in FASTA, skipping")
            skipped += 1
            continue

        # Position (GWAS Catalog is 1-based)
        try:
            pos = int(row[pos_col])
        except (ValueError, TypeError):
            logger.warning(f"Invalid position {row[pos_col]!r}, skipping")
            skipped += 1
            continue

        # Alt allele
        alt_allele = _parse_risk_allele(str(row[allele_col]))
        if alt_allele is None:
            logger.warning(f"Could not parse allele from {row[allele_col]!r}, skipping")
            skipped += 1
            continue
        if len(alt_allele) != 1:
            logger.warning(
                f"Indel allele {alt_allele!r} at {chrom}:{pos} — only SNPs are supported, skipping"
            )
            skipped += 1
            continue

        # Fetch reference window (pyfaidx uses 0-based half-open slices)
        pos_0 = pos - 1
        try:
            chrom_len = len(fasta[chrom])
        except Exception:
            logger.warning(f"Could not determine length of {chrom!r}, skipping")
            skipped += 1
            continue

        half = input_length // 2
        window_start = max(0, pos_0 - half)
        window_end = window_start + input_length
        if window_end > chrom_len:
            window_end = chrom_len
            window_start = max(0, window_end - input_length)
        window_start = int(window_start)
        window_end = int(window_end)

        try:
            wt_str = str(fasta[chrom][window_start:window_end]).upper()
        except Exception as exc:
            logger.warning(f"FASTA fetch failed for {chrom}:{window_start}-{window_end}: {exc}")
            skipped += 1
            continue

        var_in_window = pos_0 - window_start
        if not 0 <= var_in_window < len(wt_str):
            logger.warning(f"Variant position out of window for {chrom}:{pos}, skipping")
            skipped += 1
            continue

        ref_base = wt_str[var_in_window]
        alt_str = wt_str[:var_in_window] + alt_allele + wt_str[var_in_window + 1:]

        wt_batch.append(_encode(wt_str))
        alt_batch.append(_encode(alt_str))
        row_batch.append({**{k: row[k] for k in df.columns}, "ref_base": ref_base, "alt_allele": alt_allele})

        if len(wt_batch) >= batch_size:
            _flush()

    _flush()  # remaining items

    logger.info(f"Processed {len(results)} variants ({skipped} skipped)")

    if not results:
        logger.warning("No variants were successfully processed")
        return

    result_df = pd.DataFrame(results)
    output_file = output_dir / ve_cfg.get("output_file", "variant_effects.tsv")
    result_df.to_csv(output_file, sep="\t", index=False)
    logger.info(f"Saved variant effects to {output_file}")

    # --- Plots ---
    from enhancerdesigner.interpretation.genomic.visualization import (
        plot_variant_effect,
    )
    from enhancerdesigner.interpretation import (
        extract_bigwig_values,
        load_enhancers_from_tsv,
        load_genes_from_gtf,
    )
    from enhancerdesigner.interpretation.genomic.visualization import load_ccres_from_bed

    plot_top_n = ve_cfg.get("plot_top_n", 10)
    mapped_gene_col = ve_cfg.get("mapped_gene_col", "MAPPED_GENE")

    for tname in target_names:
        delta_col = f"delta_{tname}"
        if delta_col not in result_df.columns:
            continue

        # 1. Distribution histogram
        fig, ax = plt.subplots(figsize=(7, 4))
        deltas = result_df[delta_col].dropna().values
        ax.hist(deltas, bins=60, color="steelblue", edgecolor="none", alpha=0.85)
        ax.axvline(0, color="black", linewidth=1.0, linestyle="--")
        ax.set_xlabel(f"Δ prediction ({tname})", fontsize=12)
        ax.set_ylabel("Number of variants", fontsize=12)
        ax.set_title(f"SAD distribution — {tname}", fontsize=13)
        fig.tight_layout()
        hist_path = output_dir / f"variant_effects_histogram_{tname}.png"
        fig.savefig(hist_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved histogram to {hist_path}")

        # 2. Top-N hits — annotated WT vs ALT per-bin prediction plots
        top_rows = result_df.reindex(result_df[delta_col].abs().nlargest(plot_top_n).index)
        logger.info(f"Generating top-{plot_top_n} hit plots for {tname}")

        for rank, (_, hit) in enumerate(top_rows.iterrows(), start=1):
            chrom_raw = str(hit[chr_col]).strip()
            chrom = _normalise_chrom(chrom_raw, fasta_keys)
            if chrom is None:
                continue
            try:
                pos = int(hit[pos_col])
            except (ValueError, TypeError):
                continue
            alt_allele = str(hit["alt_allele"])
            ref_base = str(hit["ref_base"])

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
            alt_str = wt_str[:var_in_window] + alt_allele + wt_str[var_in_window + 1:]

            wt_t = _encode(wt_str).unsqueeze(0).to(device)
            alt_t = _encode(alt_str).unsqueeze(0).to(device)

            with torch.no_grad():
                both_out = model(torch.cat([wt_t, alt_t]))
                if isinstance(both_out, dict):
                    both_out = both_out[species]
            ti = target_indices[target_names.index(tname)]
            wt_bins = both_out[0, :, ti].cpu().numpy()
            alt_bins = both_out[1, :, ti].cpu().numpy()

            # Use the model's actual bin size (e.g. 128 for Enformer) for annotation
            # extraction over the full input window, not the output-derived bin size.
            model_bin_size = cfg.model.get("bin_size", 128)
            n_input_bins = input_length // model_bin_size
            # bin_size passed to plot_variant_effect should match the output bins
            bin_size = max(1, input_length // len(wt_bins))

            # Genomic annotations — load only when config paths are set
            genes = []
            if ve_cfg.get("gtf_file"):
                genes = load_genes_from_gtf(ve_cfg.gtf_file, chrom, window_start, window_end)

            phylop_scores = None
            if ve_cfg.get("phylop_file"):
                phylop_scores = extract_bigwig_values(
                    ve_cfg.phylop_file, chrom, window_start, window_end, n_input_bins, model_bin_size
                )

            ccre_tracks_data = []
            if ve_cfg.get("ccre_file"):
                ccre_tracks_data.append(
                    ("cCREs", load_ccres_from_bed(ve_cfg.ccre_file, chrom, window_start, window_end))
                )
            if ve_cfg.get("ccre_file_immune"):
                ccre_tracks_data.append(
                    ("cCREs\nImmune B/T", load_ccres_from_bed(ve_cfg.ccre_file_immune, chrom, window_start, window_end))
                )

            enhancers = []
            if ve_cfg.get("enhancer_file"):
                enhancers = load_enhancers_from_tsv(ve_cfg.enhancer_file, chrom, window_start, window_end)

            gene = str(hit.get(mapped_gene_col, "")) if mapped_gene_col in hit.index else ""
            snp = str(hit.get("SNPS", f"{chrom}:{pos}"))
            plot_title = f"#{rank}  {snp}  {ref_base}→{alt_allele}  Δ={hit[delta_col]:+.4f}  |  {tname}"
            if gene:
                plot_title += f"  [{gene}]"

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
            )
            safe_snp = snp.replace("/", "_").replace(":", "_")
            plot_path = output_dir / f"variant_effects_top{rank}_{safe_snp}_{tname}.png"
            fig.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

        logger.info(f"Saved top-{plot_top_n} hit plots for {tname}")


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
    from pyfaidx import Fasta

    from enhancerdesigner.interpretation import (
        deep_lift_shap,
        extract_bigwig_values,
        extract_cell_type_from_bigwig,
        load_enhancers_from_tsv,
        load_genes_from_gtf,
        plot_genomic_region,
    )
    from enhancerdesigner.interpretation.genomic.visualization import load_ccres_from_bed
    from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

    region_cfg = cfg.genomic_region
    fasta_only = region_cfg.get("fasta_file") is not None and len(sequences) == 0
    n = region_cfg.get("n_regions", 1) if fasta_only else min(region_cfg.get("n_regions", 1), len(sequences))

    logger.info(f"Running genomic region visualization for {n} regions")

    for i in range(n):
        row = meta.iloc[i] if not fasta_only and i < len(meta) else {}

        # Get genomic coordinates from metadata row, falling back to config values.
        # Explicit None checks are needed because OmegaConf returns None (not the default)
        # when a key exists in the config with a null value.
        row_avail = not fasta_only and i < len(meta)
        chrom = (row.get(region_cfg.chromosome_column) if row_avail else None) or region_cfg.get("chromosome")
        start_raw = (row.get(region_cfg.start_column) if row_avail else None)
        if start_raw is None:
            start_raw = region_cfg.get("start")
        start = int(start_raw) if start_raw is not None else 0
        end_raw = (row.get(region_cfg.end_column) if row_avail else None)
        if end_raw is None:
            end_raw = region_cfg.get("end")
        end = int(end_raw) if end_raw is not None else start + model.input_length

        logger.info(f"\nProcessing region {i + 1}: {chrom}:{start}-{end}")

        # Load sequence from FASTA if provided
        if region_cfg.get("fasta_file"):
            fasta = Fasta(region_cfg.fasta_file)
            sequence_str = str(fasta[chrom][start:end]).upper()
            from enhancerdesigner.utils.sequence_encoding import seq_to_indices

            seq_tensor = torch.from_numpy(seq_to_indices(sequence_str)).unsqueeze(0).to(device)
        else:
            seq_tensor = sequences[i : i + 1].to(device)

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

            targets_full = extract_bigwig_values(bigwig_file, chrom, start, end, n_input_bins, model_bin_size)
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
                region_cfg.phylop_file, chrom, start, end, n_input_bins, model_bin_size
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
            ccre_tracks=ccre_tracks,
        )

    logger.info("Completed genomic region visualization")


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
    # Skip TSV loading when:
    #  - only genomic_region is requested and a fasta_file is provided (sequences
    #    are fetched directly from the genome inside run_genomic_region), or
    #  - only variant_effects is requested (the task reads its own data from
    #    variant_effects.gwas_file + fasta_file).
    _task_set = set(cfg.tasks)
    _fasta_only = (
        (_task_set == {"genomic_region"} and cfg.genomic_region.get("fasta_file") is not None)
        or _task_set == {"variant_effects"}
    )
    if _fasta_only:
        meta = pd.DataFrame()
        sequences = torch.empty(0)
        logger.info("Skipping TSV loading: genomic_region task with fasta_file")
    elif cfg.data.get("zarr_root") is not None:
        sequences, meta = load_sequences_from_zarr(cfg.data)
        logger.info(f"Loaded {len(sequences)} sequences from zarr, shape {sequences.shape}")
    else:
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
        elif task == "variant_effects":
            run_variant_effects(model, sequences, meta, cfg, device, output_dir)
        else:
            logger.warning(f"Unknown task: {task!r}, skipping")

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
