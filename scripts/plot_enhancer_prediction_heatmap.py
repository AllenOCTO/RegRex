#!/usr/bin/env python3
"""Plot cell-type x enhancer prediction heatmaps from an evaluation manifest.

Loads each model in a validated-enhancer evaluation manifest, scores every
enhancer in the manifest's table (FASTA fetch + ``forward_onehot``, mean over
output bins — exactly as the validated-enhancer evaluator does), and writes one
heatmap per model: predicted cell types (model output tracks) on the rows,
enhancers grouped by their annotated target cell type on the columns.

Usage:
    uv run python scripts/plot_enhancer_prediction_heatmap.py \
        conf/eval/motor_cortex_enhancers.manifest.template.yaml \
        --output-dir enhancer_prediction_heatmaps

    # reveal per-enhancer specificity by z-scoring each column across cell types
    uv run python scripts/plot_enhancer_prediction_heatmap.py MANIFEST.yaml \
        --normalize per_enhancer
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf

from enhancerdesigner.evaluation.evaluator import _load_eval_model
from enhancerdesigner.evaluation.manifest import (
    EvaluationManifest,
    ValidatedEnhancerEntry,
    validate_validated_enhancer_entry,
)
from enhancerdesigner.evaluation.plots import (
    NORMALIZE_MODES,
    build_prediction_matrix,
    matrix_to_dataframe,
    order_enhancers_by_target,
    plot_prediction_heatmap,
    sort_celltypes,
)
from enhancerdesigner.evaluation.validated_enhancers import (
    model_output_subdir,
    score_validated_enhancer_entry,
)
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _heatmap_for_entry(
    entry: ValidatedEnhancerEntry,
    output_dir: Path,
    *,
    device: str,
    normalize: str,
    cmap: str | None,
    dpi: int,
) -> None:
    """Score one manifest entry's enhancers and write its heatmap + score table."""
    logger.info("Loading model '%s'", entry.name)
    model = _load_eval_model(entry.model, device=device)
    try:
        validate_validated_enhancer_entry(entry=entry, model=model)
        scored = score_validated_enhancer_entry(entry=entry, model=model)
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    matrix = build_prediction_matrix(
        scores=scored.scores,
        celltypes=scored.track_names,
        enhancer_ids=scored.table[entry.enhancer_id_column].astype(str).tolist(),
        target_labels=scored.table[entry.target_column].astype(str).tolist(),
    )
    matrix = sort_celltypes(matrix)
    matrix, spans = order_enhancers_by_target(matrix)

    slug = model_output_subdir(entry.name)
    matrix_to_dataframe(matrix).to_csv(output_dir / f"{slug}__scores.csv")
    plot_prediction_heatmap(
        matrix,
        spans,
        output_path=output_dir / f"{slug}__heatmap.png",
        title=f"{entry.name}\n{len(matrix.celltypes)} cell types x {len(matrix.enhancer_ids)} enhancers",
        normalize=normalize,
        cmap=cmap,
        dpi=dpi,
    )
    logger.info(
        "Model '%s': %d cell types x %d enhancers (normalize=%s)",
        entry.name,
        len(matrix.celltypes),
        len(matrix.enhancer_ids),
        normalize,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path, help="Path to the evaluation manifest YAML.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("enhancer_prediction_heatmaps"),
        help="Directory for the per-model heatmaps and score CSVs.",
    )
    parser.add_argument("--device", default=_default_device(), help="Torch device (default: cuda if available).")
    parser.add_argument(
        "--normalize",
        choices=NORMALIZE_MODES,
        default="none",
        help="Value transform: 'none' (raw), 'per_enhancer' (z-score each enhancer across cell types), "
        "or 'per_celltype' (z-score each cell type across enhancers).",
    )
    parser.add_argument(
        "--cmap", default=None, help="Matplotlib colormap (default: viridis for raw, RdBu_r for z-score)."
    )
    parser.add_argument("--dpi", type=int, default=200, help="Figure resolution.")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.manifest)
    entries = EvaluationManifest.from_config(cfg).validated_enhancer_entries
    if not entries:
        msg = f"No validated_enhancer_eval entries found in {args.manifest}"
        logger.error(msg)
        raise ValueError(msg)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Producing heatmaps for %d model(s) -> %s", len(entries), args.output_dir)
    for entry in entries:
        _heatmap_for_entry(
            entry,
            args.output_dir,
            device=args.device,
            normalize=args.normalize,
            cmap=args.cmap,
            dpi=args.dpi,
        )


if __name__ == "__main__":
    main()
