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
from tqdm import tqdm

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
    for seq in tqdm(sequences, desc="Encoding", unit="seq"):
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
        from enhancerdesigner.data.sequence_data import SequenceData
        from enhancerdesigner.utils.sequence_encoding import indices_to_seq

        seqs = [indices_to_seq(sequences[i].numpy()) for i in range(len(sequences))]
        seq_data = SequenceData(seqs, model)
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

        from enhancerdesigner.data.sequence_data import SequenceData
        from enhancerdesigner.utils.sequence_encoding import indices_to_seq

        seqs = [indices_to_seq(species_seqs[i].numpy()) for i in range(len(species_seqs))]
        seq_data = SequenceData(seqs, model)
        emb = extract_layer_embeddings(
            model,
            seq_data,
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
    from enhancerdesigner.data.sequence_data import SequenceData
    from enhancerdesigner.interpretation import contribution_scores
    from enhancerdesigner.utils.sequence_encoding import indices_to_seq
    from enhancerdesigner.utils.visualize_contributions import (
        plot_contribution_scores,
    )

    cont_cfg = cfg.contributions
    n = min(cont_cfg.n_sequences, len(sequences))
    species_col = cfg.data.get("species_column")
    default_species = cfg.get("species")
    seq_col = cfg.data.sequence_column
    input_len = sequences.shape[1]

    for i in tqdm(range(n), desc="Contributions", unit="seq"):
        row = meta.iloc[i]
        species = row[species_col] if species_col and species_col in meta.columns else default_species
        seq_str = indices_to_seq(sequences[i].numpy())
        seq_data = SequenceData([seq_str], model)

        scores_tensor, _onehot = contribution_scores(
            model,
            seq_data,
            target_idx=cont_cfg.target_idx,
            method=cont_cfg.method,
            species=species,
        )
        scores_np = scores_tensor[0, 0].cpu().numpy()  # (L, 4)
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
        else:
            logger.warning(f"Unknown task: {task!r}, skipping")

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
