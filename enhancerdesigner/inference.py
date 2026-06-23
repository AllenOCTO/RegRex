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
        task=embeddings \\
        embeddings.layer=model.transformer \\
        embeddings.umap.color_by=[class,primary_tcp]

    # Contribution scores for the first 10 sequences
    uv run python enhancerdesigner/inference.py \\
        model=enformer_pretrained \\
        data.file_path=my_enhancers.tsv \\
        data.sequence_column=enhancer_sequence \\
        task=contributions \\
        contributions.n_sequences=10 contributions.method=saliency_map
"""

from pathlib import Path
from typing import Any

import hydra
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

# Suppress noisy runtime warnings from numpy/torch/tangermeme internals.
# warnings.filterwarnings("ignore", category=RuntimeWarning)
# warnings.filterwarnings("ignore", category=UserWarning)
from enhancerdesigner.data.base import BaseSequenceData
from enhancerdesigner.data.sequence_data import SequenceData
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

matplotlib.use("Agg")

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def sanitize_track_name(track_name: str, max_length: int = 100) -> str:
    """Sanitize track name for safe use in filenames.

    Replaces non-alphanumeric characters with underscores and truncates
    to max_length to avoid filesystem path length limitations.

    Parameters
    ----------
    track_name
        Original track name (may contain special chars like : / etc.)
    max_length
        Maximum length for sanitized name (default: 100)

    Returns
    -------
    Sanitized track name safe for filesystem use
    """
    # Replace non-alphanumeric chars with underscore
    sanitized = "".join(c if c.isalnum() else "_" for c in track_name)
    # Remove leading/trailing underscores and collapse multiple underscores
    sanitized = "_".join(filter(None, sanitized.split("_")))
    # Truncate if too long
    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length]
    return sanitized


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
        msg = f"Column {seq_col!r} not found in {cfg_data.file_path}. Available columns: {list(df.columns)}"
        logger.error(msg)
        raise ValueError(msg)

    df = df.dropna(subset=[seq_col]).reset_index(drop=True)

    logger.info(f"Loaded {len(df)} sequences from {cfg_data.file_path}")
    return df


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

    logger.info(f"Loading {len(dataset)} sequences from zarr (split={split}, chroms={chroms})")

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


def load_sequences_from_synthetic(cfg_data: DictConfig, target_length: int) -> tuple[torch.Tensor, pd.DataFrame]:
    """Generate synthetic sequences with embedded motifs.

    Creates random DNA sequences with specific motifs embedded at defined positions,
    useful for controlled interpretation experiments.

    Parameters
    ----------
    cfg_data
        The ``data`` sub-config (``conf/data/inference/synthetic.yaml``).
        Should contain:
        - ``n_sequences``: Number of sequences to generate
        - ``motifs``: Dictionary mapping motif strings to position lists
        - ``background``: "random" or "uniform" (default: "random")
        - ``seed``: Random seed for reproducibility
    target_length
        Length of sequences to generate (typically model.input_length).

    Returns
    -------
    Tuple of:
    - Integer-encoded sequences ``(N, L)`` — dtype int64
    - Metadata DataFrame with sequence indices and motif information
    """
    from enhancerdesigner.data.synthetic import generate_synthetic_sequence
    from enhancerdesigner.utils.sequence_encoding import seq_to_indices

    n_sequences = cfg_data.get("n_sequences", 1)
    motifs = cfg_data.get("motifs", None)
    background = cfg_data.get("background", "random")
    seed = cfg_data.get("seed", 42)

    logger.info(f"Generating {n_sequences} synthetic sequences of length {target_length}")
    if motifs:
        logger.info(f"Embedding motifs: {list(motifs.keys())}")

    sequences_list = []
    for i in range(n_sequences):
        seq_seed = seed + i if seed is not None else None
        seq = generate_synthetic_sequence(
            length=target_length, motifs=motifs, background=background, random_seed=seq_seed
        )
        seq_indices = torch.from_numpy(seq_to_indices(seq)).long()
        sequences_list.append(seq_indices)

    sequences = torch.stack(sequences_list)

    # Build metadata
    meta_dict: dict[str, Any] = {"sequence_index": list(range(n_sequences))}
    if motifs:
        meta_dict["motifs"] = [",".join(motifs.keys())] * n_sequences
    meta = pd.DataFrame(meta_dict)

    logger.info(f"Generated {len(sequences)} synthetic sequences, shape {sequences.shape}")

    return sequences, meta


# ---------------------------------------------------------------------------
# Embedding task
# ---------------------------------------------------------------------------


def run_embeddings(
    model: BaseModel,
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    output_dir: Path,
) -> torch.Tensor:
    """Extract layer embeddings. Optionally run UMAP and save plots.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    seq_data
        :class:`~enhancerdesigner.data.base.BaseSequenceData` carrying
        the encoded sequences and (optionally) per-sequence metadata.
        Per-species routing requires ``seq_data.metadata_df`` to contain
        the ``cfg.data.species_column``.
    cfg
        Full inference config.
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
    meta = seq_data.metadata_df if seq_data.metadata_df is not None else pd.DataFrame(index=range(len(seq_data)))

    if species_col and species_col in meta.columns:
        embeddings = _extract_per_species(model, seq_data, species_col, emb_cfg)
    else:
        embeddings = extract_layer_embeddings(
            model,
            seq_data,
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
    seq_data: BaseSequenceData,
    species_col: str,
    emb_cfg: DictConfig,
) -> torch.Tensor:
    """Extract embeddings separately per species head."""
    from enhancerdesigner.interpretation import extract_layer_embeddings

    meta = seq_data.metadata_df
    if meta is None or species_col not in meta.columns:
        msg = f"seq_data.metadata_df must contain the species column {species_col!r} for per-species embedding extraction."
        logger.error(msg)
        raise ValueError(msg)

    embeddings: torch.Tensor | None = None

    for species_val in meta[species_col].unique():
        mask = torch.as_tensor((meta[species_col] == species_val).to_numpy().copy(), dtype=torch.bool)
        species_data = seq_data[mask]
        logger.info(f"  {species_val}: {len(species_data)} sequences")

        emb = extract_layer_embeddings(
            model,
            species_data,
            layer_name=emb_cfg.layer,
            species=species_val,
            batch_size=emb_cfg.batch_size,
        )
        if emb.ndim == 3:
            emb = emb.mean(dim=1)
        emb = emb.cpu()
        if embeddings is None:
            embeddings = torch.zeros(len(seq_data), emb.shape[-1])
        embeddings[mask] = emb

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
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    output_dir: Path,
) -> None:
    """Compute and plot contribution scores for the first N sequences.

    Supports both gradient-based methods (model-agnostic) and tangermeme-based
    methods (optimized for Enformer). The backend is selected via
    ``contributions.backend`` config.

    Can analyze single or multiple targets. When multiple targets are specified,
    optionally saves individual results per target and/or computes aggregate statistics.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    seq_data
        :class:`~enhancerdesigner.data.base.BaseSequenceData` carrying
        the encoded sequences and (optionally) per-sequence metadata.
    cfg
        Full inference config.
    output_dir
        Directory for saved outputs.
    """
    from enhancerdesigner.utils.sequence_encoding import indices_to_onehot
    from enhancerdesigner.utils.visualize_contributions import (
        plot_contribution_scores,
    )

    cont_cfg = cfg.contributions
    backend = cont_cfg.get("backend", "gradient")
    n = min(cont_cfg.n_sequences, len(seq_data))
    species_col = cfg.data.get("species_column")
    default_species = cfg.get("species", "human")
    seq_col = cfg.data.sequence_column
    input_len = seq_data.input_length
    integer_encoded = seq_data.integer_encoded
    original_lengths = seq_data.original_lengths
    meta = seq_data.metadata_df

    # Resolve target indices
    target_indices = []
    if cont_cfg.get("targets") is not None:
        # Use new multi-target configuration
        from omegaconf import ListConfig

        from enhancerdesigner.interpretation import resolve_targets

        target_spec = cont_cfg.targets

        # Handle direct list/int from command line (e.g., contributions.targets=[0,5,10])
        if isinstance(target_spec, (list, tuple, ListConfig)):
            target_indices = list(target_spec)
            logger.info(f"Using direct target list: {target_indices}")
        elif isinstance(target_spec, int):
            target_indices = [target_spec]
            logger.info(f"Using single target: {target_spec}")
        else:
            # Use resolve_targets for complex specs (dict configs)
            target_indices = resolve_targets(target_spec, model=model, species=cont_cfg.get("species", "human"))
            logger.info(f"Resolved {len(target_indices)} targets for contribution analysis")
    elif cont_cfg.get("target_idx") is not None:
        # Legacy single target
        target_indices = [cont_cfg.target_idx]
    else:
        # Default: sum over all tracks (None)
        target_indices = [None]

    # Multi-target settings
    multi_cfg = cont_cfg.get("multi_target", {})
    save_individual = multi_cfg.get("save_individual", True) if len(target_indices) > 1 else False
    aggregate = multi_cfg.get("aggregate", False) if len(target_indices) > 1 else False
    output_subdir = multi_cfg.get("output_subdir", "by_target")

    # Create subdirectory for individual targets if needed
    by_target_dir = output_dir / output_subdir
    if save_individual:
        by_target_dir.mkdir(exist_ok=True)

    logger.info(f"Computing contributions using {backend} backend for {len(target_indices)} target(s)")
    device = str(seq_data.device)

    # Storage for aggregate analysis
    all_attributions: dict[str, Any] | None = {} if aggregate else None

    for target_idx in tqdm(target_indices, desc="Processing targets", disable=len(target_indices) == 1):
        target_str = str(target_idx) if target_idx is not None else "all"
        logger.info(f"\nProcessing target: {target_str}")

        # Determine output directory for this target
        if save_individual and len(target_indices) > 1:
            curr_output_dir = by_target_dir / f"target_{target_str}"
            curr_output_dir.mkdir(exist_ok=True)
        else:
            curr_output_dir = output_dir

        for i in tqdm(range(n), desc=f"Computing attributions (target {target_str})", leave=False):
            row = meta.iloc[i]
            species = row[species_col] if species_col and species_col in meta.columns else default_species
            seq_tensor = integer_encoded[i : i + 1].to(device)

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
                    target=target_idx,
                    n_shuffles=cont_cfg.get("n_shuffles", 10),
                    batch_size=cont_cfg.get("batch_size", 1),
                    random_state=cont_cfg.get("random_state", 42),
                    device=device,
                    species=species,
                )
                # Convert from (1, 4, length) to (1, 1, length, 4) for compatibility
                scores_tensor = attributions.permute(0, 2, 1).unsqueeze(1)

                # Store for aggregation
                if aggregate:
                    if target_idx not in all_attributions:
                        all_attributions[target_idx] = []
                    all_attributions[target_idx].append(attributions)
            else:
                # Use gradient-based backend
                from enhancerdesigner.interpretation import contribution_scores

                scores_tensor, _onehot = contribution_scores(
                    model,
                    seq_data[i : i + 1],
                    target_idx=target_idx,
                    method=cont_cfg.method,
                    species=species,
                )

            scores_np = scores_tensor[0, 0].detach().cpu().numpy()  # (L, 4)
            seq_np = integer_encoded[i].cpu().numpy()  # (L,)

            # Crop to the actual sequence region (non-padding).
            # For synthetic data, metadata might not have sequence column
            if seq_col in row and pd.notna(row[seq_col]):
                raw_len = original_lengths[i]
            else:
                # Use full sequence if column not available (e.g., synthetic data)
                raw_len = input_len

            pad_total = input_len - raw_len
            left_pad = max(pad_total // 2, 0)
            scores_crop = scores_np[left_pad : left_pad + raw_len]
            seq_crop = seq_np[left_pad : left_pad + raw_len]

            # Build a descriptive title from metadata columns
            title_parts = [f"seq_{i}"]
            if len(target_indices) > 1:
                title_parts.append(f"target_{target_str}")
            for col in cfg.data.get("metadata_columns", []) or []:
                if col in meta.columns and col != seq_col and col in row and pd.notna(row[col]):
                    title_parts.append(f"{col}={row[col]}")
            title = "  |  ".join(title_parts)

            # For very long sequences (>5000 bp), skip the detailed logo plot
            # as it's too slow and unreadable. Rely on tangermeme visualizations instead.
            max_logo_length = 5000
            if len(scores_crop) <= max_logo_length:
                logger.debug(f"Plotting contributions for sequence {i}, target {target_str}")
                fig = plot_contribution_scores(scores_crop, seq_crop, style=cont_cfg.style, title=title)

                # Maintain backwards compatibility: use simple naming when only one target
                if len(target_indices) == 1:
                    filename = f"contributions_{i}.png"
                else:
                    filename = f"contributions_seq{i}_target{target_str}.png"

                fig.savefig(curr_output_dir / filename, dpi=200, bbox_inches="tight")
                plt.close(fig)
            else:
                logger.info(
                    f"Skipping detailed logo plot for sequence {i} (length {len(scores_crop)} > {max_logo_length}). "
                    f"See importance track and zoomed logo plots instead."
                )

            # Create additional visualizations for tangermeme backend
            if backend == "tangermeme":
                from tangermeme.plot import plot_logo

                logger.info(f"Creating additional tangermeme visualizations for sequence {i}, target {target_str}...")

                # Compute importance (sum of absolute attributions across nucleotides)
                importance = attributions.abs().sum(dim=1).squeeze(0)  # (length,)

                # 1. Importance track across full sequence
                # For very long sequences, downsample for plotting performance
                max_plot_points = 50000
                seq_len = len(importance)

                if seq_len > max_plot_points:
                    logger.debug(f"Sequence length {seq_len} > {max_plot_points}, downsampling importance track")
                    # Downsample by averaging in windows
                    window_size = seq_len // max_plot_points
                    importance_np = importance.cpu().numpy()
                    # Trim to make length divisible by window_size
                    trim_len = (len(importance_np) // window_size) * window_size
                    importance_trimmed = importance_np[:trim_len]
                    importance_downsampled = importance_trimmed.reshape(-1, window_size).mean(axis=1)
                    x_coords = torch.arange(0, trim_len, window_size)
                else:
                    importance_downsampled = importance.cpu().numpy()
                    x_coords = torch.arange(seq_len)

                top_k = 5
                top_positions = importance.topk(min(top_k, len(importance))).indices

                logger.debug("Plotting importance track...")
                fig_imp, ax_imp = plt.subplots(figsize=(15, 4))
                ax_imp.plot(x_coords, importance_downsampled)
                ax_imp.set_xlabel("Position")
                ax_imp.set_ylabel("Importance (sum of abs attributions)")
                ax_imp.set_title(f"Importance Track: {title}")
                # Mark top positions
                for pos in top_positions[:5]:
                    ax_imp.axvline(x=pos.item(), color="red", alpha=0.3, linestyle="--")
                ax_imp.grid(alpha=0.3)
                plt.tight_layout()

                if len(target_indices) == 1:
                    imp_filename = f"importance_track_{i}.png"
                else:
                    imp_filename = f"importance_track_seq{i}_target{target_str}.png"

                logger.debug(f"Saving importance track to {imp_filename}")
                fig_imp.savefig(curr_output_dir / imp_filename, dpi=150, bbox_inches="tight")
                plt.close(fig_imp)

                # 2. Auto-zoomed logo plot around most important position
                logger.debug("Creating zoomed logo plot...")
                if len(importance) > 0:
                    most_important_pos = top_positions[0].item()
                    window_size = 200  # bases around the peak
                    start_pos = max(0, most_important_pos - window_size // 2)
                    end_pos = min(len(importance), most_important_pos + window_size // 2)

                    fig_logo, ax_logo = plt.subplots(figsize=(12, 3))
                    plot_logo(attributions[0].cpu().numpy(), ax=ax_logo, start=start_pos, end=end_pos)
                    ax_logo.set_xlabel(f"Position (centered on {most_important_pos})")
                    ax_logo.set_ylabel("Attribution Score")
                    ax_logo.set_title(f"Zoomed Attributions: {start_pos}-{end_pos}\n{title}")
                    plt.tight_layout()

                    if len(target_indices) == 1:
                        logo_filename = f"attribution_logo_zoomed_{i}.png"
                    else:
                        logo_filename = f"attribution_logo_zoomed_seq{i}_target{target_str}.png"

                    logger.debug(f"Saving logo plot to {logo_filename}")
                    fig_logo.savefig(curr_output_dir / logo_filename, dpi=150, bbox_inches="tight")
                    plt.close(fig_logo)

                logger.info(f"  ✓ Completed visualizations for sequence {i}, target {target_str}")

        logger.info(f"Saved {n} contribution plots for target {target_str} to {curr_output_dir}")

    # Compute aggregate statistics if requested
    if aggregate and all_attributions:
        logger.info("\nComputing aggregate statistics across targets...")
        for seq_idx in range(n):
            # Stack attributions for this sequence across all targets
            seq_attrs = [all_attributions[t][seq_idx] for t in target_indices if t in all_attributions]
            if seq_attrs:
                attr_stack = torch.stack(seq_attrs)  # (n_targets, 1, 4, length)
                mean_attr = attr_stack.mean(dim=0)
                std_attr = attr_stack.std(dim=0)
                max_attr = attr_stack.max(dim=0).values

                # Save aggregate tensors
                torch.save(
                    {
                        "mean": mean_attr,
                        "std": std_attr,
                        "max": max_attr,
                        "target_indices": target_indices,
                        "sequence_index": seq_idx,
                    },
                    output_dir / f"contributions_aggregate_seq{seq_idx}.pt",
                )

        logger.info(f"Saved aggregate statistics to {output_dir}")


# ---------------------------------------------------------------------------
# Seqlets analysis task
# ---------------------------------------------------------------------------


def run_seqlets(
    model: BaseModel,
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    output_dir: Path,
) -> None:
    """Discover and annotate important sequence patterns (seqlets).

    Computes attributions using deep_lift_shap, then identifies seqlets
    (important sequence patterns) and optionally annotates them with known motifs.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    seq_data
        :class:`~enhancerdesigner.data.base.BaseSequenceData` carrying
        the encoded sequences and (optionally) per-sequence metadata.
    cfg
        Full inference config.
    output_dir
        Directory for saved outputs.
    """
    from tangermeme.plot import plot_logo

    from enhancerdesigner.interpretation import analyze_seqlets, deep_lift_shap
    from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

    sequences = seq_data.integer_encoded
    device = str(seq_data.device)

    seqlets_cfg = cfg.seqlets
    n = min(seqlets_cfg.get("n_sequences", len(sequences)), len(sequences))

    target_idx = seqlets_cfg.get("target_idx", 0)
    target_names = getattr(model, "target_names", None)

    # Get species from config (for multi-species models)
    species = cfg.get("species", "human")

    # Get target name, handling both single-species (list) and multi-species (dict)
    if target_names is not None:
        if isinstance(target_names, dict):
            # Multi-species model
            if species in target_names and target_idx < len(target_names[species]):
                target_name = target_names[species][target_idx]
            else:
                target_name = str(target_idx)
        elif isinstance(target_names, (list, tuple)) and target_idx < len(target_names):
            # Single-species model
            target_name = target_names[target_idx]
        else:
            target_name = str(target_idx)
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
        species=species,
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
                safe_target = target_name.replace(" ", "_")
                fig.savefig(
                    output_dir / f"seqlet_{rank}_{motif_name.replace(' ', '_')}_{safe_target}.png",
                    dpi=150,
                    bbox_inches="tight",
                )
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
                ax.set_title(
                    f"Seqlet {idx + 1}: seq={example_idx}, pos={start}-{end}, score={row['attribution']:.3f}  [{target_name}]"
                )
                plt.tight_layout()
                safe_target = target_name.replace(" ", "_")
                fig.savefig(output_dir / f"seqlet_{idx + 1}_{safe_target}.png", dpi=150, bbox_inches="tight")
                plt.close(fig)

            logger.info(f"Saved {n} seqlet visualizations to {output_dir}")


# ---------------------------------------------------------------------------
# Marginalization task
# ---------------------------------------------------------------------------


def run_marginalization(
    model: BaseModel,
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    device: str,
    output_dir: Path,
) -> None:
    """Run motif marginalization analysis.

    Tests the effect of specific motifs on model predictions by inserting them
    at various positions in the input sequences and measuring prediction changes.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    seq_data
        :class:`~enhancerdesigner.data.base.BaseSequenceData` carrying the encoded
        sequences.
    cfg
        Full inference config.
    device
        Torch device string.
    output_dir
        Directory for saved outputs.
    """
    from enhancerdesigner.interpretation import run_marginalization_analysis

    marg_cfg = cfg.marginalization
    motifs = marg_cfg.get("motifs", [])

    if not motifs:
        logger.warning("No motifs specified for marginalization analysis. Skipping.")
        return

    logger.info(f"Running marginalization analysis on {len(seq_data)} sequences with {len(motifs)} motifs")

    # Get species for multi-species models
    species = cfg.get("species", "human")

    # Run analysis
    results = run_marginalization_analysis(
        model=model,
        seq_data=seq_data,
        motifs=motifs,
        device=device,
        batch_size=marg_cfg.get("batch_size", 32),
        position_testing=marg_cfg.get("position_testing"),
        output_dir=output_dir,
        species=species,
    )

    # Save detailed results
    torch.save(results, output_dir / "marginalization_results.pt")
    logger.info(f"Saved marginalization results to {output_dir / 'marginalization_results.pt'}")

    # Create comparison visualizations if multiple motifs
    if len(motifs) > 1:
        from enhancerdesigner.interpretation import compare_motif_effects

        compare_motif_effects(results, top_k=min(10, len(motifs)), output_dir=output_dir)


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


def _compute_variant_rankings(
    result_df: pd.DataFrame,
    track_names: list[str],
    cfg: DictConfig,
) -> pd.DataFrame:
    """Compute per-variant rankings across all tracks.

    For each track, computes:
    - rank_{track}: Rank by absolute delta (1 = largest effect)
    - percentile_{track}: Percentile of absolute delta (0-100)
    - is_top_{k}_{track}: Boolean flag for top-k variants (optional)

    Also computes cross-track summary:
    - n_tracks_significant: Number of tracks where variant is in top-k

    Parameters
    ----------
    result_df
        DataFrame with delta_{track} columns.
    track_names
        List of track names.
    cfg
        per_variant_ranking config section.

    Returns
    -------
    DataFrame with ranking columns added.
    """
    flag_threshold_k = cfg.get("flag_threshold_k", 100)
    include_percentiles = cfg.get("include_percentiles", True)
    include_binary_flags = cfg.get("include_binary_flags", True)

    # Build all new columns in a dict to avoid DataFrame fragmentation
    new_columns: dict[str, Any] = {}

    for track in track_names:
        delta_col = f"delta_{track}"
        if delta_col not in result_df.columns:
            continue

        abs_deltas = result_df[delta_col].abs()

        # Rank by absolute effect (largest = rank 1)
        new_columns[f"rank_{track}"] = abs_deltas.rank(ascending=False, method="min").astype(int)

        # Percentile
        if include_percentiles:
            new_columns[f"percentile_{track}"] = abs_deltas.rank(pct=True) * 100

        # Top-k binary flag
        if include_binary_flags:
            new_columns[f"is_top{flag_threshold_k}_{track}"] = new_columns[f"rank_{track}"] <= flag_threshold_k

    # Count how many tracks show top-k effects
    if include_binary_flags:
        flag_cols = [f"is_top{flag_threshold_k}_{track}" for track in track_names]
        flag_cols = [c for c in flag_cols if c in new_columns]
        if flag_cols:
            new_columns["n_tracks_significant"] = sum(new_columns[c] for c in flag_cols).astype(int)

    # Concatenate all new columns at once (avoids fragmentation)
    rankings = pd.concat([result_df, pd.DataFrame(new_columns)], axis=1)

    return rankings


def _select_top_variants_for_track(
    result_df: pd.DataFrame,
    track_name: str,
    cfg: DictConfig,
) -> tuple[pd.DataFrame, float]:
    """Select important variants for one track using configured threshold method.

    Parameters
    ----------
    result_df
        DataFrame with delta_{track} column.
    track_name
        Name of the track to analyze.
    cfg
        per_celltype_selection config section.

    Returns
    -------
    filtered_df
        Variants that pass selection criteria, sorted by abs(delta).
    threshold
        The threshold value used (for reporting and visualization).
    """
    delta_col = f"delta_{track_name}"
    if delta_col not in result_df.columns:
        return pd.DataFrame(), 0.0

    abs_deltas = result_df[delta_col].abs()
    method = cfg.get("method", "top_k")

    if method == "top_k":
        k = cfg.get("top_k", 100)
        k = min(k, len(abs_deltas))  # cap at available variants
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
        adapt_cfg = cfg.get("adaptive_threshold", {})
        adapt_method = adapt_cfg.get("method", "mad")

        if adapt_method == "mad":
            median = abs_deltas.median()
            mad = (abs_deltas - median).abs().median()
            n_mad = adapt_cfg.get("n_mad", 2.0)
            threshold = median + n_mad * mad

        elif adapt_method == "iqr":
            q1, q3 = abs_deltas.quantile([0.25, 0.75])
            iqr = q3 - q1
            n_iqr = adapt_cfg.get("n_iqr", 1.5)
            threshold = q3 + n_iqr * iqr

        elif adapt_method == "zscore":
            mean = abs_deltas.mean()
            std = abs_deltas.std()
            n_std = adapt_cfg.get("n_std", 2.0)
            threshold = mean + n_std * std

        else:
            logger.warning(f"Unknown adaptive threshold method {adapt_method!r}, using MAD")
            median = abs_deltas.median()
            mad = (abs_deltas - median).abs().median()
            threshold = median + adapt_cfg.get("n_mad", 2.0) * mad

        mask = abs_deltas >= threshold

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

    # Build filtered dataframe
    filtered = result_df[mask].copy()
    filtered["abs_delta"] = abs_deltas[mask]
    filtered["threshold_used"] = threshold
    filtered["delta_percentile"] = abs_deltas[mask].rank(pct=True) * 100
    filtered = filtered.sort_values("abs_delta", ascending=False).reset_index(drop=True)

    return filtered, threshold


def _plot_track_distribution(
    result_df: pd.DataFrame,
    track_name: str,
    threshold: float,
    output_path: Path,
) -> None:
    """Plot distribution of variant effects for one track with threshold line.

    Parameters
    ----------
    result_df
        DataFrame with delta_{track} column.
    track_name
        Name of the track.
    threshold
        Threshold value to mark on the plot.
    output_path
        Path to save the plot.
    """
    delta_col = f"delta_{track_name}"
    if delta_col not in result_df.columns:
        return

    deltas = result_df[delta_col].values
    abs_deltas = np.abs(deltas)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Left: signed delta distribution
    ax = axes[0]
    ax.hist(deltas, bins=60, color="steelblue", edgecolor="none", alpha=0.85)
    ax.axvline(0, color="black", linewidth=1.0, linestyle="--", label="Zero")
    ax.set_xlabel(f"Δ prediction ({track_name})", fontsize=11)
    ax.set_ylabel("Number of variants", fontsize=11)
    ax.set_title(f"Signed effect distribution — {track_name}", fontsize=12)
    ax.legend(frameon=False)

    # Right: absolute delta with threshold
    ax = axes[1]
    ax.hist(abs_deltas, bins=60, color="coral", edgecolor="none", alpha=0.85)
    ax.axvline(threshold, color="red", linewidth=2.0, linestyle="-", label=f"Threshold = {threshold:.4f}")
    n_above = (abs_deltas >= threshold).sum()
    ax.set_xlabel(f"|Δ| prediction ({track_name})", fontsize=11)
    ax.set_ylabel("Number of variants", fontsize=11)
    ax.set_title(f"Absolute effect with threshold — {track_name}\n({n_above} variants selected)", fontsize=12)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Variant effects task
# ---------------------------------------------------------------------------


def run_variant_effects(
    model: BaseModel,
    cfg: DictConfig,
    output_dir: Path,
) -> None:
    """Compute predicted effect of SNPs on model output.

    Accepts VCF/BCF/GVCF (set ``variant_effects.vcf_file``) or GWAS
    Catalog TSV (set ``variant_effects.gwas_file``).  For each variant a
    reference-genome window of ``model.input_length`` bp is centred on the
    variant position.  WT and ALT sequences are run through the model and
    the per-bin delta (ALT − WT) is summed and reported per requested
    target track.  Only biallelic SNPs are supported; indels and symbolic
    alleles are skipped.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    cfg
        Full inference config.
    output_dir
        Directory for saved outputs.
    """
    from pyfaidx import Fasta

    from enhancerdesigner.data.variant_data import VariantData
    from enhancerdesigner.utils.sequence_encoding import PADDING_INDEX, seq_to_indices

    ve_cfg = cfg.variant_effects

    # --- Resolve target indices / names (model-dependent, format-independent) ---
    target_idx_cfg = ve_cfg.get("target_idx", None)
    if target_idx_cfg is None:
        target_indices = None
    elif isinstance(target_idx_cfg, int):
        target_indices = [target_idx_cfg]
    else:
        target_indices = list(target_idx_cfg)

    species = cfg.get("species")
    if isinstance(model.target_names, dict):
        if species is None:
            species = "human"
            logger.info(f"No species specified; defaulting to '{species}' for multi-species model")
        if species not in model.target_names:
            available = list(model.target_names.keys())
            logger.error("Species %r not in model target_names. Available: %s", species, available)
            raise ValueError(f"Species '{species}' not in model target_names. Available: {available}")
        all_target_names = model.target_names[species]
    else:
        all_target_names = model.target_names

    if target_indices is None:
        target_indices = list(range(len(all_target_names)))
        logger.info(f"target_idx not specified; using all {len(target_indices)} available targets")

    target_names = [all_target_names[i] for i in target_indices]

    # --- Load variants via VariantData ---
    vcf_file = ve_cfg.get("vcf_file", None)
    gwas_file = ve_cfg.get("gwas_file", None)
    max_variants = ve_cfg.get("max_variants")

    if vcf_file is not None:
        variant_data = VariantData.from_vcf(
            vcf_path=vcf_file,
            fasta_path=ve_cfg.fasta_file,
            input_length=model.input_length,
            max_variants=max_variants,
        )
    elif gwas_file is not None:
        variant_data = VariantData.from_tsv(
            tsv_path=gwas_file,
            fasta_path=ve_cfg.fasta_file,
            input_length=model.input_length,
            sep=ve_cfg.get("separator", "\t"),
            chr_col=ve_cfg.get("chr_col", "CHR_ID"),
            pos_col=ve_cfg.get("pos_col", "CHR_POS"),
            allele_col=ve_cfg.get("allele_col", "STRONGEST SNP-RISK ALLELE"),
            max_variants=max_variants,
        )
    else:
        logger.error("variant_effects requires either 'vcf_file' or 'gwas_file'")
        raise ValueError("variant_effects requires either 'vcf_file' or 'gwas_file' to be set")

    if len(variant_data) == 0:
        logger.warning("No valid variants to process")
        return

    input_length = model.input_length
    batch_size = ve_cfg.get("batch_size", 32)
    device = str(next(model.parameters()).device)
    model.eval()

    # --- GPU inference ---
    results: list[dict] = []
    pbar = tqdm(total=len(variant_data), desc="GPU processing", unit="var")

    for wt_batch_t, alt_batch_t, meta_batch in variant_data.iter_batches(batch_size):
        n = len(wt_batch_t)
        # Stack WT and ALT so one forward pass handles both halves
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

    if not results:
        logger.warning("No variants were successfully processed")
        return

    result_df = pd.DataFrame(results)
    output_file = output_dir / ve_cfg.get("output_file", "variant_effects.tsv")
    result_df.to_csv(output_file, sep="\t", index=False)
    logger.info(f"Saved variant effects to {output_file}")

    # Save targets metadata for downstream analysis
    targets_metadata_file = output_file.parent / "targets.txt"
    targets_df = pd.DataFrame(
        {
            "index": range(len(target_names)),
            "genome": "hg38",
            "identifier": target_names,
            "description": target_names,
        }
    )
    targets_df.to_csv(targets_metadata_file, sep="\t", index=False)
    logger.info(f"Saved targets metadata ({len(targets_df)} targets) to {targets_metadata_file}")

    # --- Multi-track prioritization (only when multiple tracks are analyzed) ---
    if len(target_names) > 1:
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
                        _plot_track_distribution(result_df, track, threshold, plot_path)
                else:
                    logger.warning(f"  {track}: No variants passed selection criteria")

            logger.info(f"Saved per-track results to {pcs_output_dir}")

    # --- Plots ---
    from enhancerdesigner.interpretation import (
        extract_bigwig_values,
        load_enhancers_from_tsv,
        load_genes_from_gtf,
    )
    from enhancerdesigner.interpretation.genomic.visualization import (
        load_ccres_from_bed,
        plot_variant_effect,
    )

    # Re-open FASTA for top-hit sequence visualization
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

    for tname in target_names:
        delta_col = f"delta_{tname}"
        if delta_col not in result_df.columns:
            continue

        # Sanitize track name for safe filenames
        safe_tname = sanitize_track_name(tname)

        # 1. Distribution histogram
        fig, ax = plt.subplots(figsize=(7, 4))
        deltas = result_df[delta_col].dropna().to_numpy()
        ax.hist(deltas, bins=60, color="steelblue", edgecolor="none", alpha=0.85)
        ax.axvline(0, color="black", linewidth=1.0, linestyle="--")
        ax.set_xlabel(f"Δ prediction ({tname})", fontsize=12)
        ax.set_ylabel("Number of variants", fontsize=12)
        ax.set_title(f"SAD distribution — {tname}", fontsize=13)
        fig.tight_layout()
        hist_path = output_dir / f"variant_effects_histogram_{safe_tname}.png"
        fig.savefig(hist_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved histogram to {hist_path}")

        # 2. Top-N hits — annotated WT vs ALT per-bin prediction plots
        top_rows = result_df.reindex(result_df[delta_col].abs().nlargest(plot_top_n).index)
        logger.info(f"Generating top-{plot_top_n} hit plots for {tname}")

        for rank, (_, hit) in enumerate(top_rows.iterrows(), start=1):
            # "chrom" and "pos" are normalized and stored by VariantData factory methods
            chrom = str(hit["chrom"])
            try:
                pos = int(hit["pos"])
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
            alt_str = wt_str[:var_in_window] + alt_allele + wt_str[var_in_window + 1 :]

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

            # Pretty-print cell type name (remove underscores, capitalize properly)
            pretty_tname = tname.replace("_", " ").strip()

            # Multi-line title with one piece of info per line
            plot_title = f"{snp}  {ref_base}→{alt_allele}\n"
            plot_title += f"Δ = {hit[delta_col]:+.4f}\n"
            plot_title += f"{pretty_tname}"
            # Only add gene if it exists and is not empty/placeholder
            if gene and gene.strip() and gene.strip() != ".":
                plot_title += f"\n[{gene}]"

            # Adjust figure width based on plot region
            plot_start_custom = ve_cfg.get("plot_start", None)
            plot_end_custom = ve_cfg.get("plot_end", None)
            figsize_width_cfg = ve_cfg.get("figsize_width", None)

            if figsize_width_cfg is not None:
                # Use explicit width from config
                figsize_width = figsize_width_cfg
            elif plot_start_custom is not None and plot_end_custom is not None:
                plot_width = plot_end_custom - plot_start_custom
                # Scale width: smaller regions need narrower plots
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
            fig.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

        logger.info(f"Saved top-{plot_top_n} hit plots for {tname}")


# ---------------------------------------------------------------------------
# Saturation mutagenesis task
# ---------------------------------------------------------------------------


def run_saturation_mutagenesis(
    model: BaseModel,
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    output_dir: Path,
) -> None:
    """Run in-silico saturation mutagenesis (ISM) via tangermeme.

    For each sequence, every possible single-nucleotide substitution is
    evaluated and the per-position importance score is derived as the
    Euclidean distance between the substitution prediction and the
    reference prediction, then mean-subtracted so the observed base reads
    as a deviation from background.

    Results per sequence are saved as:

    * ``saturation_mutagenesis_{i}.npy`` — raw ISM tensor, shape
      ``(L, 4)`` (positions × nucleotides), storing the summed-output
      delta for each substitution.
    * ``saturation_mutagenesis_{i}.png`` — sequence logo coloured by
      ISM score.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    seq_data
        Encoded sequences and optional metadata.
    cfg
        Full inference config.
    output_dir
        Directory for saved outputs.
    """
    from tangermeme.plot import plot_logo
    from tangermeme.saturation_mutagenesis import saturation_mutagenesis

    from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

    ism_cfg = cfg.saturation_mutagenesis
    target_idx = ism_cfg.get("target_idx", 0)
    n = min(ism_cfg.get("n_sequences", len(seq_data)), len(seq_data))
    batch_size = ism_cfg.get("batch_size", 8)
    hypothetical = ism_cfg.get("hypothetical", True)
    verbose = ism_cfg.get("verbose", True)
    device = str(seq_data.device)
    species = cfg.get("species", None)

    # Resolve target name for axis labels
    target_names = getattr(model, "target_names", None)
    if target_names is not None:
        if isinstance(target_names, dict):
            sp = species or "human"
            target_name = (
                target_names.get(sp, [str(target_idx)])[target_idx] if isinstance(target_idx, int) else str(target_idx)
            )
        elif isinstance(target_names, (list, tuple)) and isinstance(target_idx, int) and target_idx < len(target_names):
            target_name = target_names[target_idx]
        else:
            target_name = str(target_idx)
    else:
        target_name = str(target_idx)

    sequences = seq_data.integer_encoded[:n].to(device)
    # tangermeme expects channels-first one-hot: (N, 4, L)
    onehot = indices_to_onehot(sequences).permute(0, 2, 1).to(device)  # (N, 4, L)

    seq_len = onehot.shape[2]
    # Resolve start/end for the ISM window.  Default: 50 bp centred in the sequence.
    # tangermeme positive end is non-inclusive (Python slice semantics); end=-1 maps to
    # seq_len so the last nucleotide is included.
    cfg_start = ism_cfg.get("start", None)
    cfg_end = ism_cfg.get("end", None)
    if cfg_start is None and cfg_end is None:
        centre = seq_len // 2
        ism_start = max(0, centre - 5)
        ism_end = min(seq_len, centre + 5)  # non-inclusive
    else:
        ism_start = int(cfg_start) if cfg_start is not None else 0
        ism_end = int(cfg_end) if cfg_end is not None else -1

    logger.info(
        "Running saturation mutagenesis on %d sequences (target %s: %s)",
        n,
        target_idx,
        target_name,
    )

    # Wrap model so tangermeme can call it with channels-first one-hot input
    # and get a scalar per sequence (summed over bins for the target track).
    class _ISMWrapper(torch.nn.Module):
        def __init__(self, inner: BaseModel, ti: int, sp: str | None) -> None:
            super().__init__()
            self.inner = inner
            self.ti = ti
            self.sp = sp

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, 4, L) channels-first from tangermeme
            x_cl = x.permute(0, 2, 1)  # → (B, L, 4) channels-last for forward_onehot
            out = self.inner.forward_onehot(x_cl, self.sp)
            if isinstance(out, dict):
                out = out[self.sp]
            # Sum over bins → (B, tracks), then select target
            return out.sum(dim=1)[:, self.ti : self.ti + 1]  # (B, 1)

    wrapped = _ISMWrapper(model, target_idx, species).to(device)
    wrapped.eval()

    # Determine which devices to use.  If multiple CUDA devices are available
    # (or explicitly listed via config), sequences are distributed across them
    # in parallel via threads — PyTorch releases the GIL during CUDA ops so
    # threads genuinely overlap.
    import copy
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cfg_devices = ism_cfg.get("devices", None)
    if cfg_devices is not None:
        ism_devices = list(cfg_devices)
    elif device.startswith("cuda") and torch.cuda.device_count() > 1:
        ism_devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    else:
        ism_devices = [device]

    if len(ism_devices) > 1:
        logger.info("Multi-GPU ISM: distributing %d sequences across %s", n, ism_devices)

    # One model copy per device (created once, reused across sequences).
    wrapped_per_device = {d: copy.deepcopy(wrapped).to(d).eval() for d in ism_devices}

    save_npy = ism_cfg.get("save_npy", True)
    save_logo = ism_cfg.get("save_logo", True)
    plot_region = ism_cfg.get("plot_region", None)  # [start_bp, end_bp] within the window, or null

    import numpy as np

    def _ism_single(seq_idx: int, dev: str) -> tuple[int, torch.Tensor]:
        """Run ISM for one sequence on a specific device, return (idx, attr cpu)."""
        seq_oh = onehot[seq_idx : seq_idx + 1].to(dev)
        with torch.no_grad():
            a = saturation_mutagenesis(
                wrapped_per_device[dev],
                seq_oh,
                start=ism_start,
                end=ism_end,
                batch_size=batch_size,
                hypothetical=hypothetical,
                verbose=False,  # always suppressed; our own tqdm below tracks progress
                device=dev,
            )  # (1, 4, L_window)
        return seq_idx, a.cpu()[0]  # (4, L_window)

    results: dict[int, torch.Tensor] = {}
    with ThreadPoolExecutor(max_workers=len(ism_devices)) as pool:
        # Round-robin device assignment so sequences spread evenly.
        futures = {pool.submit(_ism_single, i, ism_devices[i % len(ism_devices)]): i for i in range(n)}
        with tqdm(total=n, desc="ISM sequences", disable=not verbose) as pbar:
            for fut in as_completed(futures):
                seq_idx, attr_i = fut.result()
                results[seq_idx] = attr_i
                pbar.update(1)

    for i in range(n):
        attr_i = results[i]  # (4, L_window)

        if save_npy:
            npy_path = output_dir / f"saturation_mutagenesis_{i}.npy"
            # Save as (L_window, 4) — positions × bases
            np.save(str(npy_path), attr_i.numpy().T)
            logger.info("Saved ISM scores for sequence %d to %s", i, npy_path)

        if save_logo:
            png_path = output_dir / f"saturation_mutagenesis_{i}.png"

            # plot_region is relative to the ISM window
            if plot_region is not None:
                start_bp, end_bp = int(plot_region[0]), int(plot_region[1])
                logo_slice = attr_i[:, start_bp:end_bp]
            else:
                logo_slice = attr_i

            fig, ax = plt.subplots(figsize=(max(10, logo_slice.shape[1] // 50), 3))
            plot_logo(logo_slice, ax=ax)  # expects (4, L)
            ax.set_title(f"ISM — sequence {i} — {target_name}", fontsize=11)
            ax.set_xlabel("Position (bp)")
            ax.set_ylabel("ISM score")
            fig.tight_layout()
            fig.savefig(png_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info("Saved ISM logo for sequence %d to %s", i, png_path)

    logger.info("Saturation mutagenesis complete (%d sequences)", n)


# ---------------------------------------------------------------------------
# Genomic region visualization task
# ---------------------------------------------------------------------------


def _resolve_target_track(
    target_track: int | str | None,
    target_names: list[str] | dict[str, list[str]],
    species: str,
) -> int:
    """Resolve a track name or index to an integer index.

    Args:
        target_track: Track name (str), index (int), or None (defaults to 0).
        target_names: Model target names — list for single-species, dict keyed by
            species for multi-species models.
        species: Species key used when target_names is a dict.

    Returns:
        Integer track index.

    Raises:
        ValueError: If a track name string is given but not found in target_names.
    """
    if target_track is None:
        return 0
    if isinstance(target_track, int):
        return target_track
    # String name: look up in the appropriate list.
    names: list[str] = target_names.get(species, []) if isinstance(target_names, dict) else list(target_names)
    if target_track not in names:
        preview = names[:10]
        msg = f"Track name {target_track!r} not found in target_names. Available (first 10): {preview}"
        logger.error(msg)
        raise ValueError(msg)
    return names.index(target_track)


def run_genomic_region(
    model: BaseModel,
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    output_dir: Path,
) -> None:
    """Visualize model predictions with genomic annotations.

    Creates comprehensive multi-panel plots showing predictions, targets,
    attributions, genes, conservation, and regulatory elements for genomic regions.

    Parameters
    ----------
    model
        Model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
    seq_data
        :class:`~enhancerdesigner.data.base.BaseSequenceData` carrying
        the encoded sequences and (optionally) per-sequence metadata.
    cfg
        Full inference config.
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

    sequences = seq_data.integer_encoded
    meta = seq_data.metadata_df if seq_data.metadata_df is not None else pd.DataFrame()
    device = str(next(model.parameters()).device)

    region_cfg = cfg.genomic_region
    fasta_only = region_cfg.get("fasta_file") is not None and len(sequences) == 0

    # When fasta_only and no metadata was loaded into seq_data, try loading a
    # coordinate-only TSV directly (e.g. bcell_region.tsv with chrom/start/end).
    if fasta_only and meta.empty and cfg.data.get("file_path") not in (None, "???"):
        meta = pd.read_csv(cfg.data.file_path, sep=cfg.data.separator)
        if cfg.data.max_sequences is not None:
            meta = meta.head(cfg.data.max_sequences)
        logger.info("Loaded %d region coordinate(s) from %s", len(meta), cfg.data.file_path)

    n = (
        min(region_cfg.get("n_regions", 1), len(meta))
        if fasta_only and not meta.empty
        else region_cfg.get("n_regions", 1)
        if fasta_only
        else min(region_cfg.get("n_regions", 1), len(sequences))
    )

    logger.info(f"Running genomic region visualization for {n} regions")

    for i in range(n):
        # Use metadata rows for coordinates even in fasta_only mode.
        row_avail = i < len(meta)
        row: pd.Series | dict = meta.iloc[i] if row_avail else {}

        # Get genomic coordinates from metadata row, falling back to config values.
        # Explicit None checks are needed because OmegaConf returns None (not the default)
        # when a key exists in the config with a null value.
        chrom = (row.get(region_cfg.chromosome_column) if row_avail else None) or region_cfg.get("chromosome")
        start_raw = row.get(region_cfg.start_column) if row_avail else None
        if start_raw is None:
            start_raw = region_cfg.get("start")
        start = int(start_raw) if start_raw is not None else 0
        end_raw = row.get(region_cfg.end_column) if row_avail else None
        if end_raw is None:
            end_raw = region_cfg.get("end")
        end = int(end_raw) if end_raw is not None else start + model.input_length

        logger.info(f"\nProcessing region {i + 1}: {chrom}:{start}-{end}")

        # Load sequence from FASTA if provided
        if region_cfg.get("fasta_file"):
            from enhancerdesigner.utils.sequence_encoding import seq_to_indices

            # Auto-centre the provided region to model.input_length when sizes differ.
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
            seq_tensor = torch.from_numpy(seq_to_indices(sequence_str)).long().unsqueeze(0).to(device)
        else:
            seq_tensor = sequences[i : i + 1].to(device)

        # Run model prediction
        logger.info("Running model prediction...")
        species = region_cfg.get("species", "human")
        with torch.no_grad():
            predictions = model(seq_tensor)
            if isinstance(predictions, dict):
                predictions = predictions[species]
            predictions = predictions.cpu().numpy()[0]  # (n_bins, n_targets)

        # target_track accepts a track name (str) or index (int); falls back to
        # legacy target_idx key for backward compatibility.
        target_track = region_cfg.get("target_track", region_cfg.get("target_idx", 0))
        target_idx = _resolve_target_track(target_track, model.target_names, species)
        pred_for_target = predictions[:, target_idx]

        # Bin geometry (needed for both BigWig loading and PhyloP)
        model_bin_size = cfg.model.get("bin_size", 128)
        n_input_bins = (end - start) // model_bin_size

        # Load target data from BigWig
        bigwig_file = region_cfg.get("bigwig_file")
        if bigwig_file:
            logger.info(f"Loading target data from {bigwig_file}")
            targets_full = extract_bigwig_values(bigwig_file, chrom, start, end, n_input_bins, model_bin_size)
            cell_type = region_cfg.get("cell_type_name") or extract_cell_type_from_bigwig(bigwig_file)
        else:
            targets_full = np.zeros(n_input_bins)
            cell_type = region_cfg.get("cell_type_name") or None
            # No target data — suppress the target track so it doesn't render as a flat zero line
            from omegaconf import OmegaConf

            viz_override = OmegaConf.create({"visualization": {"show_target": False}})
            cfg = OmegaConf.merge(cfg, {"genomic_region": viz_override})  # type: ignore[assignment]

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
                species=species,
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
    load_dotenv()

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

    # Validate species for multi-species models.
    # target_names is a dict when the model has per-species output heads.
    if isinstance(model.target_names, dict) and cfg.get("species") is None:
        available = list(model.target_names.keys())
        msg = (
            f"Model has multiple species heads {available} but 'species' is not set. "
            f"Add species={available[0]!r} (or another species) to your command."
        )
        logger.error(msg)
        raise ValueError(msg)

    # Load and encode sequences into a SequenceData container that
    # carries the per-sequence metadata alongside the encoded tensor.
    # Skip sequence encoding for tasks that source their own sequences,
    # but still load TSV metadata (coordinates, labels) when a file is provided.
    #  - genomic_region: sequences come from FASTA; TSV provides chrom/start/end
    #  - variant_effects: reads its own GWAS/VCF file; no TSV needed
    _task = cfg.task
    _variant_only = _task == "variant_effects"
    _genomic_region_fasta = _task == "genomic_region" and cfg.genomic_region.get("fasta_file") is not None
    if _variant_only:
        seq_data = SequenceData.from_integer_encoded(
            torch.empty(0, model.input_length, dtype=torch.long),
            input_length=model.input_length,
        )
    elif _genomic_region_fasta:
        # Sequences will be fetched from FASTA inside run_genomic_region.
        # Metadata (chrom/start/end) is loaded there directly from cfg.data when needed.
        seq_data = SequenceData.from_integer_encoded(
            torch.empty(0, model.input_length, dtype=torch.long),
            input_length=model.input_length,
        )
        logger.info("Skipping sequence encoding: genomic_region will fetch sequences from FASTA")
    elif cfg.data.get("source") == "synthetic":
        sequences, meta = load_sequences_from_synthetic(cfg.data, model.input_length)
        seq_data = SequenceData.from_integer_encoded(sequences, input_length=model.input_length, metadata_df=meta)
        logger.info(f"Generated {len(seq_data)} synthetic sequences, shape {seq_data.integer_encoded.shape}")
    elif cfg.data.get("zarr_root") is not None:
        sequences, meta = load_sequences_from_zarr(cfg.data)
        seq_data = SequenceData.from_integer_encoded(sequences, input_length=model.input_length, metadata_df=meta)
        logger.info(f"Loaded {len(seq_data)} sequences from zarr, shape {seq_data.integer_encoded.shape}")
    else:
        meta = load_sequences_from_tabular(cfg.data)
        seq_data = SequenceData.from_model(
            meta[cfg.data.sequence_column].tolist(),
            model=model,
            metadata_df=meta,
        )
        logger.info(f"Encoded {len(seq_data)} sequences, shape {seq_data.integer_encoded.shape}")

    # Run task
    task = cfg.task
    logger.info(f"Running task: {task}")
    if task == "embeddings":
        run_embeddings(model, seq_data, cfg, output_dir)
    elif task == "contributions":
        run_contributions(model, seq_data, cfg, output_dir)
    elif task == "seqlets":
        run_seqlets(model, seq_data, cfg, output_dir)
    elif task == "saturation_mutagenesis":
        run_saturation_mutagenesis(model, seq_data, cfg, output_dir)
    elif task == "marginalization":
        run_marginalization(model, seq_data, cfg, device, output_dir)
    elif task == "genomic_region":
        run_genomic_region(model, seq_data, cfg, output_dir)
    elif task == "variant_effects":
        run_variant_effects(model, cfg, output_dir)
    else:
        msg = f"Unknown task: {task!r}. Valid tasks: embeddings, contributions, seqlets, saturation_mutagenesis, marginalization, genomic_region, variant_effects"
        logger.error(msg)
        raise ValueError(msg)

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
