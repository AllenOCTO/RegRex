"""Marginalization analysis task."""

from pathlib import Path

import torch
from omegaconf import DictConfig

from enhancerdesigner.data.base import BaseSequenceData
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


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

    Args:
        model: Model implementing BaseModel.
        seq_data: BaseSequenceData carrying the encoded sequences.
        cfg: Full inference config.
        device: Torch device string.
        output_dir: Directory for saved outputs.
    """
    from enhancerdesigner.interpretation import run_marginalization_analysis

    marg_cfg = cfg.marginalization
    motifs = marg_cfg.get("motifs", [])

    if not motifs:
        logger.warning("No motifs specified for marginalization analysis. Skipping.")
        return

    logger.info(f"Running marginalization analysis on {len(seq_data)} sequences with {len(motifs)} motifs")

    species = cfg.get("species", "human")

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

    torch.save(results, output_dir / "marginalization_results.pt")
    logger.info(f"Saved marginalization results to {output_dir / 'marginalization_results.pt'}")

    if len(motifs) > 1:
        from enhancerdesigner.interpretation import compare_motif_effects

        compare_motif_effects(results, top_k=min(10, len(motifs)), output_dir=output_dir)
