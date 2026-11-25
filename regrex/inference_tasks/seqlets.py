"""Seqlets analysis task."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from omegaconf import DictConfig

from regrex.data.inputs.base import BaseSequenceData
from regrex.inference_tasks._common import resolve_target_name
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def run_seqlets(
    model: BaseModel,
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    output_dir: Path,
) -> None:
    """Discover and annotate important sequence patterns (seqlets).

    Computes attributions using deep_lift_shap, then identifies seqlets
    (important sequence patterns) and optionally annotates them with known motifs.

    Args:
        model: Model implementing BaseModel.
        seq_data: BaseSequenceData carrying encoded sequences and optional metadata.
        cfg: Full config with seqlet parameters in `method`.
        output_dir: Directory for saved outputs.
    """
    from regrex.interpretation import analyze_seqlets, deep_lift_shap
    from regrex.plotting import plot_contribution_scores as plot_logo
    from regrex.utils.sequence_encoding import indices_to_onehot

    sequences = seq_data.integer_encoded
    device = cfg.get("device", str(seq_data.device))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    seqlets_cfg = cfg.method
    n = min(seqlets_cfg.get("n_sequences", len(sequences)), len(sequences))

    target_idx = seqlets_cfg.get("target_idx", 0)
    species = cfg.get("species", "human")
    target_name = resolve_target_name(target_idx, getattr(model, "target_names", None), species)

    logger.info(f"Running seqlets analysis on {n} sequences (target {target_idx}: {target_name})")

    # Process sequences
    seq_subset = sequences[:n].to(device)
    onehot = indices_to_onehot(seq_subset).to(device)  # (n, length, 4)
    onehot_tangermeme = onehot.permute(0, 2, 1)  # (n, 4, length)

    # Compute attributions; the content mask keeps fill out of mask-aware models and the scores.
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
        completeness=seqlets_cfg.get("completeness", "report"),
        content_mask=seq_data.content_mask[:n],
    )

    # Analyze seqlets
    logger.info("Analyzing seqlets...")
    X_seq = onehot  # (n, length, 4)
    X_attr = attributions.permute(0, 2, 1)  # (n, length, 4)

    motifs_file = seqlets_cfg.get("motifs_file")
    algorithm = seqlets_cfg.get("algorithm", "recursive")
    logger.info(f"Using seqlet calling algorithm: {algorithm}")
    seqlets_df, motif_idxs, motif_pvalues = analyze_seqlets(
        X_seq.cpu(),
        X_attr.cpu(),
        motifs_file,
        method=algorithm,
        additional_flanks=seqlets_cfg.get("additional_flanks", 0),
        threshold=seqlets_cfg.get("threshold", 0.01),
        min_seqlet_len=seqlets_cfg.get("min_seqlet_len", 4),
        max_seqlet_len=seqlets_cfg.get("max_seqlet_len", 25),
        window_size=seqlets_cfg.get("window_size", 21),
        flank=seqlets_cfg.get("flank", 10),
    )

    logger.info(f"Found {len(seqlets_df)} seqlets")

    seqlets_df.insert(0, "target_idx", target_idx)
    seqlets_df.insert(1, "target_name", target_name)
    seqlets_df.to_csv(output_dir / "seqlets.csv", index=False)
    logger.info(f"Saved seqlets to {output_dir / 'seqlets.csv'}")

    # Visualize top seqlets
    if seqlets_cfg.get("visualize", True) and len(seqlets_df) > 0:
        _visualize_seqlets(seqlets_df, attributions, target_name, seqlets_cfg, output_dir, plot_logo, dpi=cfg.plot.dpi)


def _visualize_seqlets(seqlets_df, attributions, target_name, seqlets_cfg, output_dir, plot_logo, *, dpi: int) -> None:
    """Visualize top seqlets by motif frequency or attribution score."""
    top_n = seqlets_cfg.get("plot_top_n", 10)

    annotated = (
        seqlets_df[seqlets_df["motif_name"].notna() & (seqlets_df["motif_name"] != "")]
        if "motif_name" in seqlets_df.columns
        else pd.DataFrame()
    )

    if len(annotated) > 0:
        motif_counts = annotated["motif_name"].value_counts()
        top_motifs = motif_counts.head(top_n)
        logger.info(f"Creating visualizations for top {len(top_motifs)} most frequent JASPAR motifs...")

        for rank, (motif_name, count) in enumerate(top_motifs.items(), start=1):
            motif_rows = annotated[annotated["motif_name"] == motif_name]
            row = motif_rows.loc[motif_rows["attribution"].abs().idxmax()]
            _plot_seqlet(attributions, row, rank, motif_name, count, target_name, output_dir, plot_logo, dpi=dpi)

        logger.info(f"Saved {len(top_motifs)} motif seqlet visualizations to {output_dir}")
    else:
        logger.info("No JASPAR-annotated seqlets found; falling back to top seqlets by attribution score.")
        seqlets_sorted = seqlets_df.sort_values("attribution", ascending=False).reset_index(drop=True)
        n_plot = min(top_n, len(seqlets_sorted))
        for idx in range(n_plot):
            row = seqlets_sorted.iloc[idx]
            _plot_seqlet_unannotated(attributions, row, idx, target_name, output_dir, plot_logo, dpi=dpi)

        logger.info(f"Saved {n_plot} seqlet visualizations to {output_dir}")


def _plot_seqlet(attributions, row, rank, motif_name, count, target_name, output_dir, plot_logo, *, dpi: int) -> None:
    """Plot a single annotated seqlet."""
    start = int(row["start"])
    end = int(row["end"])
    example_idx = int(row["example_idx"])

    # Attributions are channels-first (4, L); the logo takes (L, 4) of the plotted window.
    window = attributions[example_idx].cpu().numpy().T[start:end]
    fig = plot_logo(window, start=start, ylabel="Attribution score", figsize=(10, 3))
    ax = fig.axes[0]
    ax.set_title(
        f"#{rank} {motif_name}  (n={count})  [{target_name}]\n"
        f"seq={example_idx}, pos={start}-{end}, score={row['attribution']:.3f}"
    )
    plt.tight_layout()
    safe_target = target_name.replace(" ", "_")
    fig.savefig(
        output_dir / f"seqlet_{rank}_{motif_name.replace(' ', '_')}_{safe_target}.png",
        dpi=dpi,
        bbox_inches="tight",
    )
    plt.close(fig)


def _plot_seqlet_unannotated(attributions, row, idx, target_name, output_dir, plot_logo, *, dpi: int) -> None:
    """Plot a single unannotated seqlet (fallback)."""
    start = int(row["start"])
    end = int(row["end"])
    example_idx = int(row["example_idx"])

    # Attributions are channels-first (4, L); the logo takes (L, 4) of the plotted window.
    window = attributions[example_idx].cpu().numpy().T[start:end]
    fig = plot_logo(window, start=start, ylabel="Attribution score", figsize=(10, 3))
    ax = fig.axes[0]
    ax.set_title(
        f"Seqlet {idx + 1}: seq={example_idx}, pos={start}-{end}, score={row['attribution']:.3f}  [{target_name}]"
    )
    plt.tight_layout()
    safe_target = target_name.replace(" ", "_")
    fig.savefig(output_dir / f"seqlet_{idx + 1}_{safe_target}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
