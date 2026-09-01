"""Compare published Enformer with a locally trained checkpoint on barnyard data.

Both models predict the same 5313 human ENCODE tracks at 128 bp/bin and cover
the same center 114 688 bp of every window:

    Enformer  196 608 bp input → 896 bins × 128 bp = 114 688 bp output

Metrics reported per model:

  pearson_flat  — per-track Pearson r across ALL N × L_bins positions.  Matches
                  Figure 1c of the paper (all assays, all positions).  High because
                  it pools millions of (mostly background) positions where models agree.

  pearson_genes — per-track Pearson r on log1p(bin-mean) scalars across N loci.
                  Proxy for Figure 1b left ("across genes"): the paper sums only
                  the bins at TSS positions; we bin-mean all 896 bins because TSS
                  annotations are not stored in the barnyard zarr.

  pearson_seq   — per-track mean of per-window Pearson r (Pearson across 896 bins
                  WITHIN each single window, averaged over N windows).  This is
                  the metric logged as ``val__corr__*`` during training, so it is
                  the right number to compare against the training heatmap.

Plots approximate Enformer paper Figure 1b–c:
  Row b left  : per-CAGE-experiment Pearson r across loci     (proxy for Fig 1b left)
  Row b right : per-locus Pearson r across CAGE experiments,  (proxy for Fig 1b right)
                stratified by per-locus CAGE variance
  Row c       : per-track Pearson r (all positions) by assay  (Fig 1c)

Usage
-----
    # Test-split comparison:
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/compare_enformer_parity.py \
        --zarr /scratch/multi-species/enformer_barnyard/dataset.zarr \\
        --finetuned-model hydraruns/enformer_parity/checkpoints/final.ckpt \
        --save results/comparison.npz --plot results/comparison.png

    # Compare on validation split (to cross-check training heatmap numbers):
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/compare_enformer_parity.py \
        --split val \\
        --zarr /scratch/multi-species/enformer_barnyard/dataset.zarr \\
        --finetuned-model hydraruns/enformer_parity/checkpoints/final.ckpt \
        --save results/comparison_val.npz --plot results/comparison_val.png
"""

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from regrex.evaluation.metrics_registry import _pearson_per_locus as _pearson_across_tracks_per_locus
from regrex.models import load_model
from regrex.training.batch_utils import center_crop_target
from regrex.training.metrics import PearsonCorrPerSequencePerTarget
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


class PearsonCorrFlatPerTarget:
    """Streaming per-target Pearson r over the flattened (B * L) dimension.

    Local shim for a metric that was removed from `regrex.training.metrics`; kept
    here because the parity comparison reports it as `pearson_flat`.
    """

    def __init__(self) -> None:
        self._sum_x: torch.Tensor | None = None
        self._sum_y: torch.Tensor | None = None
        self._sum_xy: torch.Tensor | None = None
        self._sum_xx: torch.Tensor | None = None
        self._sum_yy: torch.Tensor | None = None
        self._n: int = 0

    def to(self, device: torch.device | str) -> "PearsonCorrFlatPerTarget":
        self._device = torch.device(device)
        return self

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        p = preds.reshape(-1, preds.shape[-1]).double()
        t = target.reshape(-1, target.shape[-1]).double()
        if self._sum_x is None:
            self._sum_x = torch.zeros(p.shape[-1], dtype=torch.float64, device=p.device)
            self._sum_y = torch.zeros_like(self._sum_x)
            self._sum_xy = torch.zeros_like(self._sum_x)
            self._sum_xx = torch.zeros_like(self._sum_x)
            self._sum_yy = torch.zeros_like(self._sum_x)
        self._sum_x += p.sum(dim=0)
        self._sum_y += t.sum(dim=0)
        self._sum_xy += (p * t).sum(dim=0)
        self._sum_xx += (p * p).sum(dim=0)
        self._sum_yy += (t * t).sum(dim=0)
        self._n += p.shape[0]

    def compute(self) -> torch.Tensor:
        if self._n == 0 or self._sum_x is None:
            return torch.tensor(0.0)
        n = float(self._n)
        mean_x = self._sum_x / n
        mean_y = self._sum_y / n
        cov = self._sum_xy - n * mean_x * mean_y
        var_x = self._sum_xx - n * mean_x * mean_x
        var_y = self._sum_yy - n * mean_y * mean_y
        denom = torch.sqrt(var_x.clamp(min=0) * var_y.clamp(min=0))
        return torch.where(denom > 1e-8, cov / denom, torch.zeros_like(denom))


def _pearson_across_genes_per_target(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-target Pearson r across N samples for scalar (N, C) inputs."""
    preds_c = preds - preds.mean(axis=0, keepdims=True)
    targets_c = targets - targets.mean(axis=0, keepdims=True)
    cov = np.sum(preds_c * targets_c, axis=0)
    denom = np.sqrt(np.sum(preds_c**2, axis=0) * np.sum(targets_c**2, axis=0))
    corr = np.where(denom > 1e-8, cov / denom, 0.0)
    return np.nan_to_num(corr, nan=0.0)


_DEFAULT_FINETUNED_CKPT = (
    Path(__file__).parent.parent / "hydraruns/parity_enformer/checkpoints/epoch=148-val__loss=0.42.ckpt"
)


# ---------------------------------------------------------------------------
# Assay classification
# ---------------------------------------------------------------------------

_HISTONE_PREFIXES = ("H3K", "H4K", "H2A", "H2B", "H3.3", "H3F3")


def _parse_assay_category(name: str) -> str:
    """Classify a track name into a broad assay category.

    Handles both colon-delimited Enformer names (``CAGE:brain...``,
    ``CHIP:H3K27ac:GM12878``) and underscore-prefix names (``DNASE_CD14...``).

    Returns one of: ``'CAGE'``, ``'CHIP_HISTONE'``, ``'CHIP_TF'``,
    ``'DNASE'``, ``'ATAC'``, or ``'OTHER'``.
    """
    if not name:
        return "OTHER"
    upper = name.upper()
    first = upper.replace(":", " ").replace("_", " ").split()[0]
    if first == "CAGE":
        return "CAGE"
    if first in ("DNASE", "DNASESEQ", "DNASE1", "DNASE-SEQ"):
        return "DNASE"
    if first == "ATAC":
        return "ATAC"
    if first in ("CHIP", "CHIPSEQ"):
        tokens = upper.replace(":", " ").replace("_", " ").replace("/", " ").split()
        if any(tok.startswith(h) for tok in tokens for h in _HISTONE_PREFIXES):
            return "CHIP_HISTONE"
        return "CHIP_TF"
    return "OTHER"


def _sanitize_key(name: str) -> str:
    """Convert a model display label into a safe npz array key."""
    return name.lower().replace("-", "_").replace(" ", "_")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_MODEL_LINE_COLORS: dict[str, str] = {
    "enformer": "#1D4ED8",
    "basenji2": "#B45309",
    "parity_enformer": "#059669",
    "parity_basenji2": "#059669",
}
_MODEL_LINE_DEFAULT = "#6B7280"


def _model_color(name: str) -> str:
    return _MODEL_LINE_COLORS.get(_sanitize_key(name), _MODEL_LINE_DEFAULT)


def plot_results(
    npz_path: str | Path,
    out_path: str | Path,
    include_models: list[str] | None = None,
) -> None:
    """Generate a comparison figure approximating Enformer paper Figure 1b–c.

    For each non-reference-model comparison, two rows are produced:

    * Row b — CAGE at gene TSS (proxy):

      - Panel 0 ("Across genes"): one dot = one CAGE experiment, each axis is
        that experiment's Pearson r across all loci.  Matches Fig 1b left.
      - Panels 1–3 ("Variance High/Med/Low"): one dot = one locus, each axis
        is that locus's Pearson r across CAGE experiments.  Loci stratified by
        per-locus variance of log1p(CAGE target) across experiments.  Matches
        Fig 1b right.

    * Row c — all positions per assay (matches Fig 1c exactly):
      CAGE / ChIP Histone / ChIP TF / DNase+ATAC.

    Args:
        npz_path: Path to a ``.npz`` saved by ``--save``.
        out_path: Destination ``.png`` file.
        include_models: Optional subset of model names to include, in order
            (first entry is used as the reference). ``None`` uses all models
            stored in the npz.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping plot")
        return

    data = np.load(str(npz_path), allow_pickle=True)

    if "model_names" in data:
        model_names: list[str] = list(data["model_names"])
    else:
        model_names = ["Enformer", "Basenji2"]

    if include_models is not None:
        missing = [m for m in include_models if m not in model_names]
        if missing:
            logger.warning("include_models %s not in npz (%s); skipping plot", missing, model_names)
            return
        model_names = list(include_models)

    models_data: dict[str, dict[str, np.ndarray]] = {}
    for mname in model_names:
        key = _sanitize_key(mname)
        # Support legacy two-model keys
        flat_key = (
            f"{key}_flat_r"
            if f"{key}_flat_r" in data
            else ("enformer_flat_r" if mname == "Enformer" else "basenji2_flat_r")
        )
        genes_key = (
            f"{key}_genes_r"
            if f"{key}_genes_r" in data
            else ("enformer_genes_r" if mname == "Enformer" else "basenji2_genes_r")
        )
        cage_locus_key = f"{key}_cage_locus_r"
        models_data[mname] = {
            "flat_r": data[flat_key],
            "genes_r": data[genes_key],
        }
        if cage_locus_key in data:
            models_data[mname]["cage_locus_r"] = data[cage_locus_key]

    track_names: list[str] = list(data.get("target_names", np.array([], dtype=object)))
    cage_locus_variance: np.ndarray | None = data["cage_locus_variance"] if "cage_locus_variance" in data else None
    n_tracks = len(track_names) or len(next(iter(models_data.values()))["genes_r"])
    assay_cats = [_parse_assay_category(n) for n in track_names] if track_names else ["OTHER"] * n_tracks

    reference_name = model_names[0]
    other_names = model_names[1:]
    if not other_names:
        logger.warning("Only one model in npz; nothing to compare.")
        return

    n_comparisons = len(other_names)
    n_rows = 2 * n_comparisons
    n_cols = 4

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#777777",
            "axes.linewidth": 0.6,
            "grid.color": "#E0E0E0",
            "grid.linewidth": 0.35,
            "xtick.color": "#444444",
            "ytick.color": "#444444",
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
        }
    )

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.6 * n_rows), squeeze=False)

    def _scatter_panel(
        ax: "plt.Axes",
        x_vals: np.ndarray,
        y_vals: np.ndarray,
        x_label: str,
        y_label: str,
        title: str | None = None,
        dot_color: str = "#333333",
    ) -> None:
        """Scatter with per-axis medians (top-left / bottom-right) and a cross-model r/ρ box (lower-right)."""
        import matplotlib.colors as mcolors
        from scipy import stats as scipy_stats

        finite = np.isfinite(x_vals) & np.isfinite(y_vals)
        xf, yf = x_vals[finite], y_vals[finite]
        if len(xf) == 0:
            ax.set_visible(False)
            return
        # Light tint of the dot color as panel background
        r, g, b, _ = mcolors.to_rgba(dot_color)
        ax.set_facecolor((r, g, b, 0.06))
        ax.scatter(xf, yf, s=4, alpha=0.6, color=dot_color, linewidths=0, rasterized=True, zorder=3)
        lo = max(0.0, min(float(xf.min()), float(yf.min())) - 0.02)
        hi = min(1.0, max(float(xf.max()), float(yf.max())) + 0.02)
        ax.plot([lo, hi], [lo, hi], color="#888888", lw=0.7, zorder=2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.text(
            0.05,
            0.95,
            f"median: {float(np.median(yf)):.3f}",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            ha="left",
            fontweight="bold",
            color="#111111",
        )
        ax.text(
            0.95,
            0.05,
            f"median: {float(np.median(xf)):.3f}",
            transform=ax.transAxes,
            fontsize=8,
            va="bottom",
            ha="right",
            fontweight="bold",
            color="#111111",
        )
        pearson_r = float(scipy_stats.pearsonr(xf, yf).statistic)
        spearman_r = float(scipy_stats.spearmanr(xf, yf).statistic)
        ax.text(
            0.95,
            0.13,
            f"cross-model\nr = {pearson_r:.3f}\nρ = {spearman_r:.3f}\nn = {len(xf)}",
            transform=ax.transAxes,
            fontsize=7,
            va="bottom",
            ha="right",
            color="#111111",
            bbox={
                "facecolor": "white",
                "edgecolor": "#CCCCCC",
                "boxstyle": "round,pad=0.25",
                "linewidth": 0.5,
                "alpha": 0.85,
            },
        )
        if title:
            ax.set_title(title, fontsize=8, pad=5)
        ax.set_xlabel(x_label, fontsize=7.5, color="#444444")
        ax.set_ylabel(y_label, fontsize=7.5, color="#444444")
        ax.grid(True, zorder=1, color="#DDDDDD")

    for cmp_idx, x_name in enumerate(other_names):
        y_name = reference_name
        row_b = 2 * cmp_idx
        row_c = 2 * cmp_idx + 1
        cmp_color = _model_color(x_name)  # amber for Basenji2, green for parity_enformer, …

        x_genes = models_data[x_name]["genes_r"]
        y_genes = models_data[y_name]["genes_r"]
        x_flat = models_data[x_name]["flat_r"]
        y_flat = models_data[y_name]["flat_r"]

        cage_mask = np.array([c == "CAGE" for c in assay_cats])

        # ── Row b panel 0: per-CAGE-experiment Pearson across loci ────────────
        if cage_mask.sum() > 0:
            _scatter_panel(
                axes[row_b][0],
                x_genes[cage_mask],
                y_genes[cage_mask],
                f"{x_name}",
                f"{y_name}",
                title=f"[{x_name} vs {y_name}]  CAGE at gene TSS · Across genes",
                dot_color=cmp_color,
            )
        else:
            axes[row_b][0].set_visible(False)

        # ── Row b panels 1–3: per-locus Pearson across CAGE experiments ───────
        has_locus = (
            cage_locus_variance is not None
            and "cage_locus_r" in models_data.get(x_name, {})
            and "cage_locus_r" in models_data.get(y_name, {})
        )
        if has_locus:
            x_clr = models_data[x_name]["cage_locus_r"]
            y_clr = models_data[y_name]["cage_locus_r"]
            lo3, hi3 = np.percentile(cage_locus_variance, [33.3, 66.7])
            var_splits = [
                (cage_locus_variance >= hi3, "Variance: High"),
                ((cage_locus_variance >= lo3) & (cage_locus_variance < hi3), "Variance: Medium"),
                (cage_locus_variance < lo3, "Variance: Low"),
            ]
            for col_idx, (smask, slabel) in enumerate(var_splits, start=1):
                _scatter_panel(
                    axes[row_b][col_idx],
                    x_clr[smask],
                    y_clr[smask],
                    f"{x_name} (per locus, across CAGE)",
                    f"{y_name} (per locus, across CAGE)",
                    title=f"Across CAGE experiments · {slabel}",
                    dot_color=cmp_color,
                )
        else:
            for col_idx in range(1, 4):
                axes[row_b][col_idx].set_visible(False)

        # ── Row c: all-positions Pearson by assay ─────────────────────────────
        assay_groups: list[tuple[list[str], str]] = [
            (["CAGE"], f"[{x_name} vs {y_name}]  All positions · CAGE"),
            (["CHIP_HISTONE"], "ChIP Histone"),
            (["CHIP_TF"], "ChIP TF"),
            (["DNASE", "ATAC"], "DNase/ATAC"),
        ]
        for col_idx, (cats, label) in enumerate(assay_groups):
            mask = np.array([c in cats for c in assay_cats])
            _scatter_panel(
                axes[row_c][col_idx],
                x_flat[mask],
                y_flat[mask],
                f"{x_name}",
                f"{y_name}",
                title=label,
                dot_color=cmp_color,
            )

    import matplotlib.patches as mpatches

    legend_handles = [
        mpatches.Patch(color=_model_color(x_name), label=f"{x_name}  vs  {reference_name}") for x_name in other_names
    ]
    plt.tight_layout(h_pad=2.5, w_pad=1.5)
    fig.subplots_adjust(top=0.96)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=len(legend_handles),
        fontsize=9,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        bbox_to_anchor=(0.5, 0.995),
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot to %s", out)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _center_crop_1d(x: torch.Tensor, target_length: int) -> torch.Tensor:
    """Center-crop the last dimension of x to target_length."""
    L = x.shape[-1]
    if L <= target_length:
        return x
    start = (L - target_length) // 2
    return x[..., start : start + target_length]


class ModelBundle(NamedTuple):
    name: str
    input_length: int | None  # None = use zarr sequence as-is; crops when zarr is longer
    flat_metric: PearsonCorrFlatPerTarget  # cross-genome, all positions (Fig 1c)
    seq_metric: PearsonCorrPerSequencePerTarget  # per-window mean (matches training heatmap)
    collapsed_preds: list[np.ndarray]  # accumulates (B, C) bin-mean arrays
    collapsed_targets: list[np.ndarray]  # accumulates (B, C) bin-mean arrays


# ---------------------------------------------------------------------------
# Browser-track showcase
# ---------------------------------------------------------------------------

_N_PROBE_WINDOWS = 30

# Tracks from Enformer paper Figure 1d — used as defaults for --track-plot
# Tracks from Enformer paper Figure 1d + replicate examples
_PAPER_TRACK_QUERIES: tuple[str, ...] = (
    "DNASE_CD14-positive_monocyte_female",
    "DNASE_keratinocyte_female",
    "CHIP_H3K27ac_keratinocyte_female",
    "CAGE_Keratinocyte.*epidermal",
    "CAGE_Fibroblast.*Periodontal_Ligament",
    "CHIP_H3K4me3_keratinocyte_female",
)

# Tracks where all three models perform poorly (selected on genes_r, not flat_r)
_POOR_CORR_QUERIES: tuple[str, ...] = (
    "CHIP_PHB2_HepG2",  # genes_r ≈ -0.06, near-zero for all models
    "CHIP_PLRG1_HepG2",  # genes_r ≈ -0.05
    "CHIP_H3K27me3.*body_of_pancreas",  # worst histone mark: genes_r ≈ 0.18
    "CAGE_Urethra",  # worst CAGE: genes_r ≈ 0.46
)

# Tracks where published Enformer and parity_enformer disagree most (genes_r)
_DISAGREEMENT_QUERIES: tuple[str, ...] = (
    "CHIP_H3K9me3_HCT116",
    "CHIP_eGFP-ATF3_K562.*stable_transfection",
    "CHIP_ZNF316_K562",
    "CHIP_eGFP-POLR2H_K562",
)

# Default groups: (output_subfolder, queries). Used when --track-queries is not given.
_DEFAULT_TRACK_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("paper_tracks", _PAPER_TRACK_QUERIES),
    ("poor_correlation", _POOR_CORR_QUERIES),
    ("model_disagreement", _DISAGREEMENT_QUERIES),
)

# Test-split index of the window chr11:35,074,550–35,205,622 that covers the
# paper's Figure 1d region (Chr11:35,082,742–35,197,430).
_PAPER_WINDOW_IDX = 1900


def _find_tracks_by_query(track_names: list[str], query: str, max_results: int = 2) -> list[int]:
    """Return up to ``max_results`` track indices matching *query* (case-insensitive regex)."""
    import re

    return [i for i, n in enumerate(track_names) if re.search(query, n, re.IGNORECASE)][:max_results]


def _find_replicate_groups(
    track_names: list[str],
    assay: str = "CAGE",
    min_reps: int = 2,
) -> list[list[int]]:
    """Return index groups of tracks sharing the same tissue (replicates).

    Groups by stripping ENCODE experiment IDs (ENCFF*, ENCSR*) and ``__``
    suffixes, then collecting all tracks with the same resulting base name.
    """
    import re
    from collections import defaultdict

    groups: defaultdict[str, list[int]] = defaultdict(list)
    for i, name in enumerate(track_names):
        if not name.upper().startswith(assay.upper()):
            continue
        # Strip ENCODE (ENCFF/ENCSR) and FANTOM5 (CNhs) experiment IDs
        base = re.sub(r"[_\s]+(ENCFF|ENCSR|ENCEX|ENCDO|CNhs)\w+.*$", "", name, flags=re.IGNORECASE)
        base = re.sub(r"[_\s]+rep[_\s]*\d+.*$", "", base, flags=re.IGNORECASE)
        base = re.sub(r"__.*$", "", base)
        base = base.strip("_, ")
        groups[base].append(i)

    return [v for v in groups.values() if len(v) >= min_reps]


def run_track_showcase(args: argparse.Namespace) -> None:
    """Browser-style track visualization: one figure per track block.

    Uses the window at ``--window-idx`` (default: Enformer paper Chr11 window).
    For each pattern in ``--track-queries`` (default: the four tracks from
    Enformer Figure 1d), finds up to two matching tracks and saves a separate
    PNG with stacked fill-between rows for experiment replicates and all models.

    If ``--save`` NPZ exists, each figure also shows a scatter-highlight inset
    indicating where the track falls on the CAGE across-genes Pearson distribution.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.gridspec as gridspec
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        logger.warning("matplotlib not installed; skipping track showcase")
        return

    import re

    device = torch.device(args.device)

    # ── Load models ─────────────────────────────────────────────────────────
    enformer = load_model(args.enformer_model, device=args.device, mode="eval")

    model_display: list[tuple[str, object, str]] = [
        ("Enformer", enformer, "#1D4ED8"),
    ]
    ft_path = args.finetuned_model or ""
    if ft_path:
        ft = load_model(ft_path, device=args.device, mode="eval")
        model_display.append((args.finetuned_label, ft, "#059669"))

    raw_names = getattr(enformer, "target_names", [])
    enf_names: list[str] = raw_names.get(args.species, []) if isinstance(raw_names, dict) else list(raw_names)

    # ── Load genomic window ───────────────────────────────────────────────────
    loader = build_dataloader(args)
    win_preds: dict[str, np.ndarray] = {}

    def _run_inference(seq_t: torch.Tensor, tgt_t: torch.Tensor):
        """Run all models on a single-item batch; return (win_tgt, win_preds)."""
        preds = {}
        t_ref = tgt_t.to(device)
        for mn, model, _ in model_display:
            s = seq_t
            s = s.to(device)
            t = tgt_t.to(device)
            with torch.no_grad():
                out = model(s)
            if isinstance(out, dict):
                out = out[args.species]
            if out.size(1) < t.size(1):
                t, _ = center_crop_target(t, mask=None, output_length=out.size(1))
                t_ref = t
            elif out.size(1) > t.size(1):
                out = _center_crop_1d(out.permute(0, 2, 1), t.size(1)).permute(0, 2, 1)
            preds[mn] = out[0].cpu().float().numpy()
        return t_ref[0].cpu().float().numpy(), preds

    window_idx = args.window_idx if args.window_idx is not None else _PAPER_WINDOW_IDX

    if window_idx is not None:
        logger.info("Loading window %d directly from dataset", window_idx)
        item = loader.dataset[window_idx]
        seq_t = torch.from_numpy(np.asarray(item["seq"])).long().unsqueeze(0)
        tgt_t = torch.from_numpy(np.asarray(item["target"])).float().unsqueeze(0)
        win_tgt, win_preds = _run_inference(seq_t, tgt_t)
    else:
        n_probe = min(getattr(args, "n_probe", _N_PROBE_WINDOWS), len(loader.dataset))
        logger.info("Probing %d windows for track showcase", n_probe)
        probe_tgts: list[np.ndarray] = []
        probe_preds_list: dict[str, list[np.ndarray]] = {mn: [] for mn, _, _ in model_display}

        for batch in loader:
            if len(probe_tgts) >= n_probe:
                break
            seq_b, tgt_b = batch["seq"], batch["target"]
            for mn, model, _ in model_display:
                s = seq_b
                s = s.to(device)
                t = tgt_b.to(device)
                with torch.no_grad():
                    out = model(s)
                if isinstance(out, dict):
                    out = out[args.species]
                if out.size(1) < t.size(1):
                    t, _ = center_crop_target(t, mask=None, output_length=out.size(1))
                elif out.size(1) > t.size(1):
                    out = _center_crop_1d(out.permute(0, 2, 1), t.size(1)).permute(0, 2, 1)
                for b in range(out.shape[0]):
                    if len(probe_tgts) + b >= n_probe:
                        break
                    probe_preds_list[mn].append(out[b].cpu().float().numpy())
            for b in range(tgt_b.shape[0]):
                if len(probe_tgts) >= n_probe:
                    break
                probe_tgts.append(tgt_b[b].float().numpy())

        assay_cats_tmp = (
            [_parse_assay_category(n) for n in enf_names]
            if enf_names
            else ["OTHER"] * (probe_tgts[0].shape[1] if probe_tgts else 0)
        )
        cage_tmp = np.array([c == "CAGE" for c in assay_cats_tmp])
        scores = [float(np.percentile(t[:, cage_tmp], 98)) if cage_tmp.sum() else float(t.max()) for t in probe_tgts]
        best_win = int(np.argmax(scores))
        logger.info("Selected window %d  (CAGE P98 = %.3f)", best_win, scores[best_win])
        win_tgt = probe_tgts[best_win]
        win_preds = {mn: probe_preds_list[mn][best_win] for mn, _, _ in model_display}

    n_bins = win_tgt.shape[0]

    # ── Select tracks ─────────────────────────────────────────────────────────
    def _clean_name(name: str) -> str:
        """Strip experiment IDs and prettify assay prefixes."""
        s = re.sub(r"[_\s]+(ENCFF|ENCSR|ENCEX|CNhs)\w+.*$", "", name, flags=re.IGNORECASE)
        s = re.sub(r"__.*$", "", s)
        s = (
            s.replace("CAGE:", "CAGE/")
            .replace("CAGE_", "CAGE/")
            .replace("DNASE:", "DNase/")
            .replace("DNASE_", "DNase/")
            .replace("CHIP:", "ChIP/")
            .replace("CHIP_", "ChIP/")
        )
        s = s.strip("_, ")[:55]
        s = re.sub(r"[_,\s]+\S{1,3}$", "", s)
        return s.strip("_, ")

    # ── Determine track groups → output subfolders ────────────────────────────
    if args.track_queries:
        # Single explicit group, no subfolder
        track_groups: list[tuple[str, list[str]]] = [
            ("", [q.strip() for q in args.track_queries.split(",") if q.strip()])
        ]
    else:
        track_groups = [(name, list(queries)) for name, queries in _DEFAULT_TRACK_GROUPS]

    # ── Shared figure settings ────────────────────────────────────────────────
    n_models = len(model_display)
    exp_colors = ["#166534", "#4ade80"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 6,
        }
    )

    has_npz = args.save and Path(args.save).exists()
    npz_data: dict = {}
    if has_npz:
        _npz = np.load(str(args.save), allow_pickle=True)
        npz_data = {k: _npz[k] for k in _npz.files}

    bin_x = np.arange(n_bins)
    out_base = Path(args.track_plot)
    stem = out_base.stem

    total_saved = 0

    for group_name, raw_queries in track_groups:
        out_dir = out_base.parent / group_name if group_name else out_base.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        track_blocks: list[tuple[str, list[int]]] = []
        for query in raw_queries:
            indices = _find_tracks_by_query(enf_names, query, max_results=2) if enf_names else []
            if indices:
                track_blocks.append((_clean_name(enf_names[indices[0]]), indices))

        if not track_blocks:
            logger.warning("No tracks matched for group %r — skipping", group_name or "(custom)")
            continue

        logger.info("Group %r: %d track block(s)", group_name or "(custom)", len(track_blocks))

        for block_idx, (block_name, track_indices) in enumerate(track_blocks):
            n_rows = len(track_indices) + n_models
            ncols = 2 if has_npz else 1
            width_ratios = [4.5, 1] if has_npz else [1]
            fig_h = n_rows * 0.9 + 1.0
            fig = plt.figure(figsize=(14 if has_npz else 11, fig_h))
            gs = gridspec.GridSpec(n_rows, ncols, figure=fig, hspace=0.0, width_ratios=width_ratios, wspace=0.05)

            def _draw_row(ax, signal, color, ylabel, title=None, is_bottom=False):
                row_ymax = max(float(np.percentile(signal, 99.5)) * 1.3, 0.01)
                clipped = np.clip(signal, 0, row_ymax)
                ax.fill_between(bin_x, 0, clipped, color=color, linewidth=0, alpha=0.85)
                ax.set_ylim(0, row_ymax)
                ax.set_xlim(0, n_bins - 1)
                ax.yaxis.set_major_locator(plt.MaxNLocator(2, min_n_ticks=1, prune="lower"))
                ax.tick_params(bottom=is_bottom, labelbottom=is_bottom, left=True, length=2, pad=1, labelsize=5.5)
                ax.spines["bottom"].set_visible(is_bottom)
                ax.set_ylabel(ylabel, fontsize=7.5, rotation=0, ha="right", va="center", labelpad=4)
                if title:
                    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", pad=4)

            row_idx = 0

            # Experiment rows (one per replicate)
            for exp_idx, track_idx in enumerate(track_indices):
                sig = win_tgt[:, track_idx]
                ax = fig.add_subplot(gs[row_idx, 0])
                lbl = "Experiment" if len(track_indices) == 1 else f"Exp. rep {exp_idx + 1}"
                ttl = block_name if exp_idx == 0 else None
                _draw_row(ax, sig, exp_colors[min(exp_idx, 1)], lbl, ttl)
                row_idx += 1

            # Model prediction rows
            for m_idx, (mn, _, mcolor) in enumerate(model_display):
                sig = win_preds[mn][:, track_indices[0]]
                ax = fig.add_subplot(gs[row_idx, 0])
                is_bottom = m_idx == n_models - 1
                _draw_row(ax, sig, mcolor, mn, is_bottom=is_bottom)
                if is_bottom:
                    ax.set_xlabel(
                        f"Bins (128 bp / bin · {n_bins} bins = {n_bins * 128 // 1000} kb)",
                        fontsize=8,
                    )
                else:
                    ax.spines["bottom"].set_visible(True)
                    ax.spines["bottom"].set_linewidth(0.4)
                    ax.spines["bottom"].set_color("#AAAAAA")
                row_idx += 1

            # Right-column scatter: where does this track fall on the genes_r distribution?
            # Background and axis limits match the assay category of the highlighted track.
            if has_npz:
                track_names_npz = list(npz_data.get("target_names", np.array([], dtype=object)))
                enf_gr = npz_data.get("enformer_genes_r", None)
                ft_key = f"{_sanitize_key(args.finetuned_label)}_genes_r"
                cmp_gr = npz_data.get(ft_key, npz_data.get("basenji2_genes_r", None))
                cmp_label = args.finetuned_label if ft_key in npz_data else "Basenji2"

                if enf_gr is not None and cmp_gr is not None and track_names_npz:
                    primary_idx = track_indices[0]
                    hi_assay = (
                        _parse_assay_category(track_names_npz[primary_idx])
                        if primary_idx < len(track_names_npz)
                        else "CAGE"
                    )
                    assay_mask = np.array([_parse_assay_category(n) == hi_assay for n in track_names_npz])
                    if assay_mask.sum() < 10:
                        assay_mask = np.ones(len(track_names_npz), dtype=bool)
                        hi_assay = "all"

                    sax = fig.add_subplot(gs[:, 1])
                    sax.scatter(
                        cmp_gr[assay_mask],
                        enf_gr[assay_mask],
                        s=4,
                        alpha=0.25,
                        color="#AAAAAA",
                        linewidths=0,
                        rasterized=True,
                    )
                    for tidx in track_indices[:1]:
                        if tidx < len(enf_gr) and tidx < len(cmp_gr):
                            sax.scatter(
                                [cmp_gr[tidx]],
                                [enf_gr[tidx]],
                                s=50,
                                color="#DC2626",
                                zorder=5,
                                linewidths=0.6,
                                edgecolors="white",
                                label=block_name[:22],
                            )
                    lo = min(float(cmp_gr[assay_mask].min()), float(enf_gr[assay_mask].min())) - 0.01
                    hi_v = max(float(cmp_gr[assay_mask].max()), float(enf_gr[assay_mask].max())) + 0.01
                    sax.plot([lo, hi_v], [lo, hi_v], color="#888", lw=0.6)
                    sax.set_xlim(lo, hi_v)
                    sax.set_ylim(lo, hi_v)
                    sax.set_aspect("equal")
                    sax.set_xlabel(cmp_label, fontsize=7.5)
                    sax.set_ylabel("Enformer", fontsize=7.5)
                    assay_label = hi_assay.title().replace("Chip", "ChIP").replace("Dnase", "DNase")
                    sax.set_title(f"{assay_label} genes_r\n(highlighted)", fontsize=7.5, pad=4)
                    sax.tick_params(labelsize=6.5)
                    sax.legend(fontsize=6, loc="upper left", framealpha=0.8, markerscale=0.8, handlelength=0.8)

            # Legend
            patches = [Patch(color=exp_colors[0], label="Experiment")]
            if len(track_indices) > 1:
                patches.append(Patch(color=exp_colors[1], label="Experiment (replicate)"))
            for mn, _, mcolor in model_display:
                patches.append(Patch(color=mcolor, label=mn))
            fig.legend(
                handles=patches,
                loc="upper right",
                fontsize=8,
                bbox_to_anchor=(0.98, 0.995),
                framealpha=0.92,
                edgecolor="#CCCCCC",
            )

            fig.subplots_adjust(left=0.14, right=0.96)

            safe = re.sub(r"[^\w]+", "_", block_name)[:40].strip("_")
            out_path = out_dir / f"{stem}_{block_idx}_{safe}.png"
            fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
            plt.close(fig)
            total_saved += 1
            logger.info("Saved track block %d/%d → %s", block_idx + 1, len(track_blocks), out_path)

    logger.info("Track showcase complete: %d figure(s) saved.", total_saved)


def plot_summary_figures(npz_path: str | Path, out_dir: str | Path) -> None:
    """Four summary figures for model comparison from a saved NPZ.

    Generates:
    * summary_per_assay.png — median genes_r per assay, grouped by model
    * summary_delta_distribution.png — Δgenes_r KDE (model − Enformer) per assay
    * summary_scatter_by_assay.png — Enformer vs parity scatter, 4 assay panels
    * summary_cdf.png — CDF of genes_r for all models
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy import stats as scipy_stats
    except ImportError:
        logger.warning("matplotlib / scipy not installed; skipping summary figures")
        return

    data = np.load(str(npz_path), allow_pickle=True)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    model_names = list(data["model_names"])
    track_names = list(data.get("target_names", np.array([], dtype=object)))
    if not track_names:
        logger.warning("No target_names in NPZ; cannot generate summary figures")
        return

    models_gr: dict[str, np.ndarray] = {}
    for mn in model_names:
        key = f"{_sanitize_key(mn)}_genes_r"
        if key in data.files:
            models_gr[mn] = np.asarray(data[key], dtype=float)
    if len(models_gr) < 2:
        logger.warning("Fewer than 2 models with genes_r; skipping summary figures")
        return

    raw_assays = [_parse_assay_category(n) for n in track_names]
    assay_cats = np.array(["DNASE" if a == "ATAC" else a for a in raw_assays])
    MAIN_ASSAYS: list[str] = ["CAGE", "DNASE", "CHIP_HISTONE", "CHIP_TF"]
    ASSAY_LABELS: dict[str, str] = {
        "CAGE": "CAGE",
        "DNASE": "DNase/ATAC",
        "CHIP_HISTONE": "ChIP Histone",
        "CHIP_TF": "ChIP TF",
    }
    ASSAY_COLORS: dict[str, str] = {
        "CAGE": "#0891B2",
        "DNASE": "#059669",
        "CHIP_HISTONE": "#7C3AED",
        "CHIP_TF": "#D97706",
    }

    model_colors = {mn: _model_color(mn) for mn in model_names}
    n_assays = len(MAIN_ASSAYS)
    n_models = len(models_gr)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "figure.facecolor": "white",
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )

    # ── Figure 1: Per-assay median genes_r grouped bar chart ──────────────────
    fig1, ax1 = plt.subplots(figsize=(9, 5))
    bar_w = 0.65 / n_models
    x_base = np.arange(n_assays)

    for m_i, (mn, gr) in enumerate(models_gr.items()):
        offset = (m_i - (n_models - 1) / 2) * bar_w
        medians, q25s, q75s = [], [], []
        for assay in MAIN_ASSAYS:
            mask = (assay_cats == assay) & np.isfinite(gr)
            vals = gr[mask]
            medians.append(float(np.median(vals)) if len(vals) else np.nan)
            q25s.append(float(np.percentile(vals, 25)) if len(vals) else np.nan)
            q75s.append(float(np.percentile(vals, 75)) if len(vals) else np.nan)
        medians_arr = np.array(medians)
        yerr = [medians_arr - np.array(q25s), np.array(q75s) - medians_arr]
        ax1.bar(x_base + offset, medians_arr, width=bar_w * 0.9, color=model_colors[mn], label=mn, alpha=0.85, zorder=3)
        ax1.errorbar(x_base + offset, medians_arr, yerr=yerr, fmt="none", color="#444", lw=1.0, capsize=3, zorder=4)

    ax1.set_xticks(x_base)
    ax1.set_xticklabels([ASSAY_LABELS[a] for a in MAIN_ASSAYS], fontsize=9)
    ax1.set_ylabel("Median genes_r  (IQR whiskers)", fontsize=9)
    ax1.set_title("Per-assay prediction performance", fontsize=11, pad=8)
    ax1.legend(fontsize=8, framealpha=0.9)
    ax1.axhline(0, color="#bbb", lw=0.6, linestyle="--", zorder=0)
    ax1.grid(axis="y", lw=0.4, color="#e8e8e8", zorder=0)
    fig1.tight_layout()
    p1 = out_p / "summary_per_assay.png"
    fig1.savefig(str(p1), dpi=150, bbox_inches="tight")
    plt.close(fig1)
    logger.info("Saved %s", p1)

    # ── Figure 2: Δ genes_r distribution per assay ────────────────────────────
    ref_name = "Enformer" if "Enformer" in models_gr else model_names[0]
    cmp_names = [mn for mn in model_names if mn != ref_name]
    ref_gr = models_gr[ref_name]

    fig2, axes2 = plt.subplots(1, n_assays, figsize=(4.0 * n_assays, 4.5))
    if n_assays == 1:
        axes2 = [axes2]
    for ax, assay in zip(axes2, MAIN_ASSAYS, strict=True):
        base_mask = (assay_cats == assay) & np.isfinite(ref_gr)
        for mn in cmp_names:
            cmp_gr = models_gr[mn]
            delta = (cmp_gr - ref_gr)[base_mask & np.isfinite(cmp_gr)]
            if len(delta) < 5:
                continue
            color = model_colors[mn]
            lo = float(np.percentile(delta, 0.5))
            hi = float(np.percentile(delta, 99.5))
            kde_x = np.linspace(lo - 0.05, hi + 0.05, 400)
            kde_y = scipy_stats.gaussian_kde(delta, bw_method=0.15)(kde_x)
            ax.fill_between(kde_x, kde_y, alpha=0.28, color=color)
            ax.plot(kde_x, kde_y, color=color, lw=1.8, label=mn)
            med = float(np.median(delta))
            ax.axvline(med, color=color, lw=1.0, linestyle="--", alpha=0.8)
        ax.axvline(0, color="#444", lw=0.9)
        ax.set_xlabel(f"Δ genes_r  (vs {ref_name})", fontsize=8)
        ax.set_title(ASSAY_LABELS[assay], fontsize=9, pad=5)
        ax.yaxis.set_visible(False)
        ax.spines["left"].set_visible(False)
    axes2[0].legend(fontsize=7.5, framealpha=0.9)
    fig2.suptitle(f"Distribution of Δ genes_r vs {ref_name}", fontsize=11, y=1.02)
    fig2.tight_layout()
    p2 = out_p / "summary_delta_distribution.png"
    fig2.savefig(str(p2), dpi=150, bbox_inches="tight")
    plt.close(fig2)
    logger.info("Saved %s", p2)

    # ── Figure 3: Enformer vs parity scatter, faceted by assay ───────────────
    parity_name = next(
        (mn for mn in cmp_names if "parity" in mn.lower()),
        cmp_names[-1] if cmp_names else None,
    )
    if parity_name is None:
        logger.warning("No comparison model found for scatter; skipping figure 3")
    else:
        par_gr = models_gr[parity_name]
        fig3, axes3 = plt.subplots(1, n_assays, figsize=(4.0 * n_assays, 4.5))
        if n_assays == 1:
            axes3 = [axes3]
        for ax, assay in zip(axes3, MAIN_ASSAYS, strict=True):
            mask = (assay_cats == assay) & np.isfinite(ref_gr) & np.isfinite(par_gr)
            xv, yv = ref_gr[mask], par_gr[mask]
            if len(xv) < 5:
                ax.set_visible(False)
                continue
            c = ASSAY_COLORS.get(assay, "#888")
            ax.scatter(xv, yv, s=3, alpha=0.35, color=c, linewidths=0, rasterized=True)
            lo = float(min(np.percentile(xv, 0.5), np.percentile(yv, 0.5))) - 0.02
            hi = float(max(np.percentile(xv, 99.5), np.percentile(yv, 99.5))) + 0.02
            ax.plot([lo, hi], [lo, hi], color="#999", lw=0.7, zorder=0)
            r, _ = scipy_stats.pearsonr(xv, yv)
            pct_above = 100.0 * float((yv > xv).sum()) / len(xv)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.set_xlabel(f"{ref_name} genes_r", fontsize=8)
            ax.set_ylabel(f"{parity_name} genes_r", fontsize=8)
            ax.set_title(
                f"{ASSAY_LABELS[assay]}\nr={r:.3f}   {pct_above:.0f}% above diagonal   n={len(xv)}",
                fontsize=8.5,
                pad=5,
            )
        fig3.suptitle(
            f"{ref_name} vs {parity_name}  —  genes_r per track",
            fontsize=11,
            y=1.02,
        )
        fig3.tight_layout()
        p3 = out_p / "summary_scatter_by_assay.png"
        fig3.savefig(str(p3), dpi=150, bbox_inches="tight")
        plt.close(fig3)
        logger.info("Saved %s", p3)

    # ── Figure 4: CDF of genes_r (all tracks + per-assay panels) ─────────────
    n_panels = 1 + n_assays
    fig4, axes4 = plt.subplots(1, n_panels, figsize=(3.6 * n_panels, 4.5), sharey=True)

    def _draw_cdf(ax: object, mask: np.ndarray, title: str) -> None:
        for mn, gr in models_gr.items():
            vals = np.sort(gr[mask & np.isfinite(gr)])
            if len(vals) == 0:
                continue
            cdf = np.arange(1, len(vals) + 1) / len(vals)
            ax.plot(vals, cdf, color=model_colors[mn], lw=1.5, label=mn)
        ax.set_xlabel("genes_r", fontsize=8)
        ax.set_title(title, fontsize=8.5, pad=5)
        ax.set_xlim(-0.3, 1.01)
        ax.set_ylim(0, 1.02)
        ax.axvline(0, color="#ccc", lw=0.5)
        ax.grid(axis="x", lw=0.3, color="#ebebeb")

    all_mask = np.ones(len(track_names), dtype=bool)
    _draw_cdf(axes4[0], all_mask, f"All tracks  (n={len(track_names)})")
    axes4[0].set_ylabel("Cumulative fraction of tracks", fontsize=8)
    axes4[0].legend(fontsize=7.5, framealpha=0.9)

    for ax, assay in zip(axes4[1:], MAIN_ASSAYS, strict=True):
        a_mask = assay_cats == assay
        _draw_cdf(ax, a_mask, f"{ASSAY_LABELS[assay]}\n(n={int(a_mask.sum())})")

    fig4.suptitle("CDF of genes_r across tracks", fontsize=11, y=1.02)
    fig4.tight_layout()
    p4 = out_p / "summary_cdf.png"
    fig4.savefig(str(p4), dpi=150, bbox_inches="tight")
    plt.close(fig4)
    logger.info("Saved %s", p4)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

_LOCAL_ZARR = "/scratch/multi-species/enformer_barnyard/dataset.zarr"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zarr", default=_LOCAL_ZARR, help="Path/URI to the barnyard zarr store")
    p.add_argument("--split-column", default="split", help="Registered sequence annotation holding train/val/test")
    p.add_argument("--species", default="human", help="Species key in the zarr (e.g. 'human')")
    p.add_argument(
        "--split",
        default="test",
        choices=["test", "val"],
        help="Which data split to evaluate on. Use 'val' to cross-check training heatmap numbers (default: test)",
    )
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--n-batches", type=int, default=None, help="Stop after this many batches (None = full split)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--enformer-model", default="enformer-pretrained", help="Model-zoo name or .ckpt path for Enformer")
    _ft_default = str(_DEFAULT_FINETUNED_CKPT) if _DEFAULT_FINETUNED_CKPT.exists() else None
    p.add_argument(
        "--finetuned-model",
        default=_ft_default,
        metavar="PATH",
        help="Local .ckpt path for a third model (auto-detected from hydraruns/ when present; pass '' to disable)",
    )
    _ft_label_default = _DEFAULT_FINETUNED_CKPT.parent.parent.name if _DEFAULT_FINETUNED_CKPT.exists() else "scratch"
    p.add_argument(
        "--third-model-label",
        dest="finetuned_label",
        default=_ft_label_default,
        help="Display name for the third model in tables and plots",
    )
    p.add_argument("--save", default=None, metavar="PATH", help="Save per-track results to a .npz file")
    p.add_argument(
        "--plot", default=None, metavar="PATH", help="Save comparison plots to a .png file (requires --save)"
    )
    p.add_argument(
        "--track-only",
        action="store_true",
        help="Skip the comparison scan and go straight to --track-plot (requires --save NPZ to already exist)",
    )
    p.add_argument(
        "--track-plot",
        default=None,
        metavar="PATH",
        help="Base path for browser-style track figures; one .png is saved per "
        "track (e.g. --track-plot results/tracks.png produces "
        "results/tracks_1_DNase_CD14.png, etc.)",
    )
    p.add_argument(
        "--track-queries",
        default=None,
        metavar="QUERIES",
        help="Comma-separated (case-insensitive) regex patterns to select tracks "
        "for --track-plot. Each pattern returns up to 2 matching tracks "
        "(shown as replicates). Defaults to the four tracks from Enformer "
        "Figure 1d.",
    )
    p.add_argument(
        "--window-idx",
        type=int,
        default=None,
        metavar="N",
        help="Zero-based index within the test/val split to use for the track "
        "showcase. Defaults to the window covering the paper's Chr11:35.08M "
        "region (%(default)s).",
    )
    p.add_argument(
        "--n-probe",
        type=int,
        default=_N_PROBE_WINDOWS,
        metavar="N",
        help="Number of windows to scan when auto-selecting the showcase window "
        "(ignored when --window-idx is given; default: %(default)s)",
    )
    p.add_argument(
        "--summary-dir",
        default=None,
        metavar="DIR",
        help="Directory to write four per-assay summary figures from --save NPZ "
        "(summary_per_assay.png, summary_delta_distribution.png, "
        "summary_scatter_by_assay.png, summary_cdf.png)",
    )
    return p.parse_args()


def build_dataloader(args: argparse.Namespace):
    """Instantiate a ZarrDataModule and return the requested split dataloader."""
    from torch.utils.data import DataLoader

    from regrex.data.loading.lightning_datamodule import ZarrDataModule

    dm = ZarrDataModule(
        zarr_root=args.zarr,
        mode="single-species",
        species=args.species,
        split_config={
            "method": "annotation",
            "column": args.split_column,
        },
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False,
    )

    if args.split == "test":
        dm.setup(stage="test")
        loader = dm.test_dataloader()
    else:  # val
        dm.setup(stage=None)  # creates both train and val datasets
        loader = dm.val_dataloader()

    return DataLoader(
        dataset=loader.dataset,
        batch_size=loader.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=loader.num_workers,
        collate_fn=loader.collate_fn,
    )


def run_comparison(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    logger.info("Loading models onto %s", device)

    enformer = load_model(args.enformer_model, device=args.device, mode="eval")

    finetuned = None
    finetuned_model_path = args.finetuned_model or ""
    if finetuned_model_path:
        logger.info("Loading third model from %s", finetuned_model_path)
        finetuned = load_model(finetuned_model_path, device=args.device, mode="eval")

    logger.info("Building %s dataloader from %s", args.split, args.zarr)
    loader = build_dataloader(args)
    n_total = len(loader.dataset)
    logger.info("%s set: %d sequences", args.split.capitalize(), n_total)

    def _make_bundle(name: str, input_length: int | None) -> ModelBundle:
        return ModelBundle(
            name=name,
            input_length=input_length,
            flat_metric=PearsonCorrFlatPerTarget().to(device),
            seq_metric=PearsonCorrPerSequencePerTarget().to(device),
            collapsed_preds=[],
            collapsed_targets=[],
        )

    bundles: dict[str, ModelBundle] = {
        "Enformer": _make_bundle("Enformer", None),
    }
    model_map: dict[str, object] = {"Enformer": enformer}

    if finetuned is not None:
        ft_input_length = getattr(finetuned, "input_length", None)
        bundles[args.finetuned_label] = _make_bundle(args.finetuned_label, ft_input_length)
        model_map[args.finetuned_label] = finetuned

    for batch_idx, batch in enumerate(loader):
        if args.n_batches is not None and batch_idx >= args.n_batches:
            break

        if batch_idx % 50 == 0:
            logger.info("  batch %d / %s", batch_idx, args.n_batches or n_total)

        seq = batch["seq"]  # (B, L_input) integer
        target = batch["target"]  # (B, L_target, C)

        for name, bundle in bundles.items():
            model = model_map[name]

            s = seq
            if bundle.input_length is not None and seq.shape[-1] > bundle.input_length:
                s = _center_crop_1d(seq, bundle.input_length)

            s = s.to(device)
            t = target.to(device)

            with torch.no_grad():
                output = model(s)

            if isinstance(output, dict):
                output = output[args.species]  # (B, output_bins, C)

            if output.size(1) < t.size(1):
                t, _ = center_crop_target(t, mask=None, output_length=output.size(1))
            elif output.size(1) > t.size(1):
                output = _center_crop_1d(output.permute(0, 2, 1), t.size(1)).permute(0, 2, 1)

            # flat: cross-genome Pearson across all N×L positions (Fig 1c)
            bundle.flat_metric.update(output.float(), t.float())
            # seq: per-window Pearson across L bins, averaged (matches training heatmap)
            bundle.seq_metric.update(output.float(), t.float())

            out_np = output.cpu().float().numpy()
            t_np = t.cpu().float().numpy()
            bundle.collapsed_preds.append(out_np.mean(axis=1))  # (B, C)
            bundle.collapsed_targets.append(t_np.mean(axis=1))  # (B, C)

    # ---------------------------------------------------------------------------
    # Compute per-model scalar metrics
    # ---------------------------------------------------------------------------
    rows: list[dict] = []
    for name, bundle in bundles.items():
        flat_r = bundle.flat_metric.compute().cpu().numpy()  # (C,)
        seq_r = bundle.seq_metric.compute().cpu().numpy()  # (C,)
        all_preds = np.concatenate(bundle.collapsed_preds, axis=0)  # (N, C)
        all_targets = np.concatenate(bundle.collapsed_targets, axis=0)  # (N, C)
        genes_r = _pearson_across_genes_per_target(all_preds, all_targets)  # (C,)
        locus_r = _pearson_across_tracks_per_locus(all_preds, all_targets)  # (N,)
        rows.append(
            {
                "model": name,
                "pearson_flat (mean)": float(np.nanmean(flat_r)),
                "pearson_flat (median)": float(np.nanmedian(flat_r)),
                "pearson_seq (mean)": float(np.nanmean(seq_r)),
                "pearson_seq (median)": float(np.nanmedian(seq_r)),
                "pearson_genes (mean)": float(np.nanmean(genes_r)),
                "pearson_genes (median)": float(np.nanmedian(genes_r)),
                "pearson_locus (mean)": float(np.nanmean(locus_r)),
                "pearson_locus (median)": float(np.nanmedian(locus_r)),
                "_flat_r": flat_r,
                "_seq_r": seq_r,
                "_genes_r": genes_r,
                "_all_preds": all_preds,
                "_all_targets": all_targets,
            }
        )

    # ---------------------------------------------------------------------------
    # Per-track target variance and CAGE-locus metrics
    # ---------------------------------------------------------------------------
    # target_variance: per-track variance of log1p(bin-mean) across all loci.
    ref_all_targets = rows[0]["_all_targets"]  # (N, C)
    target_variance_per_track = np.log1p(ref_all_targets).var(axis=0)  # (C,)

    # CAGE-locus metrics for Fig 1b right panels:
    #   one value per TEST LOCUS, computed across CAGE experiments only.
    raw_names = getattr(enformer, "target_names", [])
    enf_names: list[str] = raw_names.get(args.species, []) if isinstance(raw_names, dict) else list(raw_names)
    cage_locus_variance: np.ndarray | None = None
    if enf_names:
        assay_cats_all = [_parse_assay_category(n) for n in enf_names]
        cage_col_mask = np.array([c == "CAGE" for c in assay_cats_all])  # (C,) bool
        if cage_col_mask.sum() > 1:
            ref_cage = ref_all_targets[:, cage_col_mask]  # (N, C_cage)
            # Per-locus variance of log1p(CAGE target) across CAGE experiments
            cage_locus_variance = np.log1p(np.clip(ref_cage, 0, None)).var(axis=1)  # (N,)
            for r in rows:
                preds_cage = r["_all_preds"][:, cage_col_mask]  # (N, C_cage)
                tgts_cage = r["_all_targets"][:, cage_col_mask]  # (N, C_cage)
                # Per-locus Pearson across CAGE experiments (log1p + z-score per experiment)
                r["_cage_locus_r"] = _pearson_across_tracks_per_locus(preds_cage, tgts_cage)  # (N,)

    # ---------------------------------------------------------------------------
    # Print comparison table
    # ---------------------------------------------------------------------------
    model_labels = [r["model"] for r in rows]
    enf_row = rows[0]

    metrics = [
        ("pearson_flat (mean)", "pearson_flat  mean   (all positions, all tracks)"),
        ("pearson_flat (median)", "pearson_flat  median (all positions, all tracks)"),
        ("pearson_seq (mean)", "pearson_seq   mean   (per-window ← training heatmap)"),
        ("pearson_seq (median)", "pearson_seq   median (per-window ← training heatmap)"),
        ("pearson_genes (mean)", "pearson_genes mean   (log1p bin-mean, proxy Fig 1b left)"),
        ("pearson_genes (median)", "pearson_genes median (log1p bin-mean, proxy Fig 1b left)"),
        ("pearson_locus (mean)", "pearson_locus mean   (across all tracks per locus)"),
        ("pearson_locus (median)", "pearson_locus median (across all tracks per locus)"),
    ]

    col_w = 12

    print("\n" + "=" * 90)
    print(f"Model comparison — {args.species} ENCODE tracks  [{args.split} split]")
    print(f"Zarr: {args.zarr}")
    if args.n_batches:
        print(f"(Limited to first {args.n_batches} batches)")
    print("=" * 90)

    header = f"{'Metric':<52}"
    for r in rows:
        header += f" {r['model'][:col_w]:>{col_w}}"
    for r in rows[1:]:
        delta_lbl = f"Δ({r['model'][:6]}-Enf)"
        header += f"  {delta_lbl:>{col_w}}"
    print(header)
    print("-" * len(header))

    for key, label in metrics:
        line = f"{label:<52}"
        for r in rows:
            line += f" {r[key]:>{col_w}.4f}"
        for r in rows[1:]:
            delta = r[key] - enf_row[key]
            line += f"  {f'{delta:+.4f}':>{col_w}}"
        print(line)

    print("=" * 90)

    # Per-track breakdown
    if enf_names:
        flat_enf = rows[0]["_flat_r"]
        top5_enf = np.argsort(flat_enf)[-5:][::-1]
        print("\nTop-5 tracks by flat Pearson r (Enformer):")
        for i in top5_enf:
            line = f"  [{i:5d}] {enf_names[i][:50]:<50}  Enf={flat_enf[i]:.4f}"
            for r in rows[1:]:
                line += f"  {r['model'][:5]}={r['_flat_r'][i]:.4f}"
            print(line)

        for r in rows[1:]:
            delta = r["_flat_r"] - flat_enf
            top5_gain = np.argsort(delta)[-5:][::-1]
            print(f"\nTop-5 tracks where {r['model']} exceeds Enformer (Δ flat r):")
            for i in top5_gain:
                print(f"  [{i:5d}] {enf_names[i][:55]:<55}  Δr={delta[i]:+.4f}")
            worst5 = np.argsort(delta)[:5]
            print(f"\nTop-5 tracks where {r['model']} degrades most vs Enformer (Δ flat r):")
            for i in worst5:
                print(f"  [{i:5d}] {enf_names[i][:55]:<55}  Δr={delta[i]:+.4f}")

    if args.save:
        save_path = args.save
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        save_dict: dict[str, np.ndarray] = {
            "model_names": np.array(model_labels, dtype=object),
            "target_names": np.array(enf_names if enf_names else [], dtype=object),
            "target_variance": target_variance_per_track,
        }
        if cage_locus_variance is not None:
            save_dict["cage_locus_variance"] = cage_locus_variance
        for r in rows:
            key = _sanitize_key(r["model"])
            save_dict[f"{key}_flat_r"] = r["_flat_r"]
            save_dict[f"{key}_seq_r"] = r["_seq_r"]
            save_dict[f"{key}_genes_r"] = r["_genes_r"]
            if "_cage_locus_r" in r:
                save_dict[f"{key}_cage_locus_r"] = r["_cage_locus_r"]

        np.savez(save_path, **save_dict)
        logger.info("Saved per-track results to %s", save_path)

    if args.plot:
        if args.save:
            model_labels_saved = [r["model"] for r in rows]
            other = [m for m in model_labels_saved if m not in ("Enformer", "Basenji2")]
            if other:
                plot_results(args.save, args.plot, include_models=["Enformer", *other])
            else:
                plot_results(args.save, args.plot)
        else:
            logger.warning("--plot requires --save; skipping plot generation")

    logger.info("Done.")


if __name__ == "__main__":
    args = parse_args()
    if not args.track_only:
        run_comparison(args)
    if args.track_plot:
        run_track_showcase(args)
    if args.summary_dir:
        if args.save:
            plot_summary_figures(args.save, args.summary_dir)
        else:
            logger.warning("--summary-dir requires --save; skipping summary figures")
