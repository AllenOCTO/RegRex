"""Embedding extraction task."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from regrex.data.inputs.base import BaseSequenceData
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def run_embeddings(
    model: BaseModel,
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    output_dir: Path,
) -> torch.Tensor:
    """Extract layer embeddings. Optionally run UMAP, t-SNE, and/or PCA and save plots.

    Output filenames default to ``embeddings.pt``, ``metadata_with_embeddings.tsv``,
    and ``{umap,tsne,pca}.png`` but can be overridden via the config:
    ``method.embeddings_filename``, ``method.metadata_filename``, and
    ``method.{umap,tsne,pca}.filename``.

    Args:
        model: Model implementing BaseModel.
        seq_data: BaseSequenceData carrying encoded sequences and optional metadata.
        cfg: Full config with embedding parameters in ``method``.
        output_dir: Directory for saved outputs.

    Returns:
        Embedding tensor (N, D).
    """
    from regrex.interpretation import extract_layer_embeddings

    emb_cfg = cfg.method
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
        embeddings_path = output_dir / emb_cfg.get("embeddings_filename", "embeddings.pt")
        torch.save(embeddings, embeddings_path)
        logger.info(f"Saved embeddings to {embeddings_path}")

    emb_np = embeddings.detach().cpu().numpy()

    # UMAP
    if emb_cfg.umap.enabled and len(meta) > emb_cfg.umap.n_neighbors:
        from umap import UMAP

        reducer = UMAP(
            n_components=2,
            random_state=cfg.seed,
            n_neighbors=emb_cfg.umap.n_neighbors,
            min_dist=emb_cfg.umap.min_dist,
        )
        coords = reducer.fit_transform(emb_np)
        meta["UMAP1"] = coords[:, 0]
        meta["UMAP2"] = coords[:, 1]

        color_cols = [c for c in (emb_cfg.umap.color_by or []) if c in meta.columns]
        if color_cols:
            _plot_scatter(
                meta,
                "UMAP1",
                "UMAP2",
                color_cols,
                output_dir,
                emb_cfg.umap.get("filename", "umap.png"),
                dpi=cfg.plot.dpi,
            )
    elif emb_cfg.umap.enabled:
        logger.warning(f"Skipping UMAP: only {len(meta)} sequences but n_neighbors={emb_cfg.umap.n_neighbors}")

    # t-SNE — OmegaConf.select handles configs that predate the tsne section
    tsne_cfg = OmegaConf.select(emb_cfg, "tsne")
    if tsne_cfg is not None and tsne_cfg.enabled and len(meta) > tsne_cfg.perplexity:
        from sklearn.manifold import TSNE

        tsne = TSNE(
            n_components=2,
            random_state=cfg.seed,
            perplexity=tsne_cfg.perplexity,
        )
        coords = tsne.fit_transform(emb_np)
        meta["tSNE1"] = coords[:, 0]
        meta["tSNE2"] = coords[:, 1]

        color_cols = [c for c in (tsne_cfg.color_by or []) if c in meta.columns]
        if color_cols:
            _plot_scatter(
                meta,
                "tSNE1",
                "tSNE2",
                color_cols,
                output_dir,
                tsne_cfg.get("filename", "tsne.png"),
                dpi=cfg.plot.dpi,
            )
    elif tsne_cfg is not None and tsne_cfg.enabled:
        logger.warning(
            "Skipping t-SNE: only %d sequences but perplexity=%d (requires n_samples > perplexity)",
            len(meta),
            tsne_cfg.perplexity,
        )

    # PCA — OmegaConf.select handles configs that predate the pca section
    pca_cfg = OmegaConf.select(emb_cfg, "pca")
    if pca_cfg is not None and pca_cfg.enabled and len(meta) >= 2:
        from sklearn.decomposition import PCA

        pca = PCA(n_components=2)
        coords = pca.fit_transform(emb_np)
        meta["PC1"] = coords[:, 0]
        meta["PC2"] = coords[:, 1]
        logger.info(
            "PCA explained variance: PC1=%.1f%%, PC2=%.1f%%",
            pca.explained_variance_ratio_[0] * 100,
            pca.explained_variance_ratio_[1] * 100,
        )

        color_cols = [c for c in (pca_cfg.color_by or []) if c in meta.columns]
        if color_cols:
            _plot_scatter(
                meta,
                "PC1",
                "PC2",
                color_cols,
                output_dir,
                pca_cfg.get("filename", "pca.png"),
                dpi=cfg.plot.dpi,
            )
    elif pca_cfg is not None and pca_cfg.enabled:
        logger.warning("Skipping PCA: need >= 2 samples, got n_samples=%d", len(meta))

    meta.to_csv(output_dir / emb_cfg.get("metadata_filename", "metadata_with_embeddings.tsv"), sep="\t", index=False)
    return embeddings


def _extract_per_species(
    model: BaseModel,
    seq_data: BaseSequenceData,
    species_col: str,
    emb_cfg: DictConfig,
) -> torch.Tensor:
    """Extract embeddings separately per species head."""
    from regrex.interpretation import extract_layer_embeddings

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


def _plot_scatter(
    meta: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_cols: list[str],
    output_dir: Path,
    filename: str,
    *,
    dpi: int = 300,
) -> None:
    """Save a scatter plot with one panel per colour column."""
    from regrex.plotting import ordered_colors, publication_style

    with publication_style():  # stays active while drawing, so every font matches
        fig, axes = plt.subplots(1, len(color_cols), figsize=(4.0 * len(color_cols), 3.4), squeeze=False)
        for ax, col in zip(axes[0], color_cols, strict=True):
            categories = meta[col].astype(str)
            colors = ordered_colors(sorted(categories.unique()))
            for name, color in colors.items():
                rows = categories == name
                ax.scatter(
                    meta.loc[rows, x_col], meta.loc[rows, y_col], s=6, alpha=0.7, color=color, linewidths=0, label=name
                )
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title(f"Coloured by {col}")
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", markerscale=2, ncol=1 + len(colors) // 20)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    logger.info(f"Saved plot to {output_dir / filename}")
