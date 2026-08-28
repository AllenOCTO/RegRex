"""
Variant effect prediction (VEP): predict the functional impact of genetic variants.

Computes SNP Activity Difference (SAD) scores by comparing model predictions
on reference vs alternative allele sequences.

Input: GWAS Catalog TSV or VCF/BCF file + reference genome FASTA.

Thin ``@hydra.main`` adapter: all science, artifact, and provenance handling live in
``regrex.experiments.variant_effects.VariantEffectExperiment`` (config composition,
model loading, device resolution) and ``regrex.inference_tasks.variant_effects``
(``predict_variants``/``run_variant_effects``, the actual compute core and runner).

Usage examples::

    # GWAS Catalog input
    uv run python regrex/variant_effects.py \\
        variant_effects.gwas_file=gwas_catalog.tsv \\
        variant_effects.fasta_file=hg38.fa \\
        model=enformer_pretrained

    # Multi-track analysis with custom thresholds
    uv run python regrex/variant_effects.py \\
        variant_effects.gwas_file=gwas_catalog.tsv \\
        variant_effects.fasta_file=hg38.fa \\
        variant_effects.target_idx=[0,1,2] \\
        variant_effects.per_celltype_selection.method=top_k \\
        variant_effects.per_celltype_selection.top_k=50
"""

import os

import hydra
import matplotlib
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

from regrex.experiments.variant_effects import VariantEffectExperiment
from regrex.utils.logger import setup_logger

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))

logger = setup_logger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config_variant_effects")
def main(cfg: DictConfig) -> None:
    """Run variant effect prediction."""
    load_dotenv()

    logger.info("Configuration:\n%s", OmegaConf.to_yaml(cfg))

    experiment = VariantEffectExperiment(config=cfg)
    logger.info(f"Output directory: {experiment.output_dir}")

    experiment.run()
    logger.info(f"Variant effect prediction complete. experiment_id={experiment.experiment_id}")


if __name__ == "__main__":
    main()
