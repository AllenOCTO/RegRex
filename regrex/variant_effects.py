"""
Variant effect prediction (VEP): predict the functional impact of genetic variants.

Computes SNP Activity Difference (SAD) scores by comparing model predictions
on reference vs alternative allele sequences.

Input: GWAS Catalog TSV or VCF/BCF file + reference genome FASTA.

Usage examples:

    # GWAS Catalog input
    uv run regrex-variant-effects \\
        variant_effects.gwas_file=gwas_catalog.tsv \\
        variant_effects.fasta_file=hg38.fa \\
        variant_effects.target_idx=0 \\
        model=enformer_pretrained

    # Multi-track analysis with custom thresholds
    uv run regrex-variant-effects \\
        variant_effects.gwas_file=gwas_catalog.tsv \\
        variant_effects.fasta_file=hg38.fa \\
        variant_effects.target_idx=[0,1,2] \\
        variant_effects.per_celltype_selection.method=top_k \\
        variant_effects.per_celltype_selection.top_k=50
"""

import os
from pathlib import Path

import hydra
import matplotlib
import torch
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from regrex._config import _config_path
from regrex.inference_tasks import run_variant_effects
from regrex.utils.logger import setup_logger

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))

logger = setup_logger(__name__)


@hydra.main(version_base=None, config_path=_config_path(), config_name="config_variant_effects")
def main(cfg: DictConfig) -> None:
    """Run variant effect prediction."""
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

    # Validate species for multi-species models
    if isinstance(model.target_names, dict) and cfg.get("species") is None:
        available = list(model.target_names.keys())
        msg = (
            f"Model has multiple species heads {available} but 'species' is not set. "
            f"Add species={available[0]!r} (or another species) to your command."
        )
        logger.error(msg)
        raise ValueError(msg)

    # Run VEP
    logger.info("Running variant effect prediction...")
    run_variant_effects(model, cfg, output_dir)
    logger.info("Variant effect prediction complete.")


if __name__ == "__main__":
    main()
