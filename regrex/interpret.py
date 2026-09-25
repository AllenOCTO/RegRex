"""
Interpretability analysis: understand what a trained model has learned.

Runs one interpretation method per invocation. Available methods:

- **contributions** — gradient or DeepLIFT attribution scores
- **seqlets** — motif discovery from attribution scores (TF-MoDISco)
- **saturation_mutagenesis** — in silico mutagenesis at every position
- **marginalization** — test effect of inserting motifs
- **genomic_region** — visualize predictions and annotations at a genomic locus

Usage examples::

    # Gradient-based contribution scores
    uv run python regrex/interpret.py \\
        method=contributions \\
        data.file_path=my_enhancers.tsv \\
        method.n_sequences=10

    # Seqlet discovery with tangermeme
    uv run python regrex/interpret.py \\
        method=seqlets \\
        data.file_path=my_enhancers.tsv \\
        method.motifs_file=data/motifs/JASPAR2024.meme

    # Saturation mutagenesis
    uv run python regrex/interpret.py \\
        method=saturation_mutagenesis \\
        data.file_path=my_enhancers.tsv

    # Contribution scores from a FASTA file
    uv run python regrex/interpret.py \\
        method=contributions \\
        data=inference/fasta \\
        data.file_path=my_sequences.fa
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
from regrex.inference import _load_seq_data
from regrex.inference_tasks import (
    run_contributions,
    run_genomic_region,
    run_marginalization,
    run_saturation_mutagenesis,
    run_seqlets,
)
from regrex.inference_tasks._common import _get_method_name
from regrex.utils.logger import setup_logger

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))

logger = setup_logger(__name__)

VALID_METHODS = (
    "contributions",
    "seqlets",
    "saturation_mutagenesis",
    "marginalization",
    "genomic_region",
)


@hydra.main(version_base=None, config_path=_config_path(), config_name="config_interpret")
def main(cfg: DictConfig) -> None:
    """Run the interpretability analysis selected by ``method.name``."""
    load_dotenv()
    method = _get_method_name(cfg, VALID_METHODS)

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

    # Load and encode sequences
    seq_data = _load_seq_data(cfg, model)

    logger.info(f"Running method: {method}")

    if method == "contributions":
        run_contributions(model, seq_data, cfg, output_dir)
    elif method == "seqlets":
        run_seqlets(model, seq_data, cfg, output_dir)
    elif method == "saturation_mutagenesis":
        run_saturation_mutagenesis(model, seq_data, cfg, output_dir)
    elif method == "marginalization":
        run_marginalization(model, seq_data, cfg, device, output_dir)
    elif method == "genomic_region":
        run_genomic_region(model, seq_data, cfg, output_dir)

    logger.info("Interpretation complete.")


if __name__ == "__main__":
    main()
