"""
Inference script: run model predictions and extract embeddings.

For interpretability tasks (contributions, seqlets, saturation mutagenesis,
marginalization, genomic region), use ``interpret.py``.

For variant effect prediction, use ``variant_effects.py``.

Usage examples::

    # Embeddings with UMAP coloured by two metadata columns
    uv run python regrex/inference.py \\
        model=enformer_pretrained \\
        data.file_path=my_enhancers.tsv \\
        data.sequence_column=enhancer_sequence \\
        data.metadata_columns=[class,primary_tcp] \\
        task=embeddings \\
        embeddings.layer=model.transformer \\
        embeddings.umap.color_by=[class,primary_tcp]

    # Embeddings from a FASTA file
    uv run python regrex/inference.py \\
        model=enformer_pretrained \\
        data=inference/fasta \\
        data.file_path=my_sequences.fa \\
        task=embeddings
"""

import os
from pathlib import Path

import hydra
import matplotlib
import torch
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from regrex.data.inference_inputs import (
    load_seq_data,
    load_sequences_from_fasta,
    load_sequences_from_synthetic,
    load_sequences_from_tabular,
    load_sequences_from_zarr,
)
from regrex.experiments.inference import InferenceExperiment
from regrex.inference_tasks import run_embeddings
from regrex.utils.logger import setup_logger

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))

logger = setup_logger(__name__)

# Re-exported for backwards compatibility; the loaders now live in
# ``regrex.data.inference_inputs`` so entry points share one public path.
__all__ = [
    "load_seq_data",
    "load_sequences_from_fasta",
    "load_sequences_from_synthetic",
    "load_sequences_from_tabular",
    "load_sequences_from_zarr",
    "main",
]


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
    seq_data = load_seq_data(cfg, model)

    # Run task
    task = cfg.get("task", None)
    if task is None:
        task = "embeddings" if "embeddings" in cfg else None
    if task is None:
        msg = "No task config found. Set task=embeddings or task=predict."
        logger.error(msg)
        raise ValueError(msg)
    logger.info(f"Running task: {task}")

    if task == "embeddings":
        run_embeddings(model, seq_data, cfg, output_dir)
    elif task == "predict":
        # Thin adapter: the model/sequences are already loaded above (shared with
        # the embeddings path), so they are injected rather than re-resolved from
        # cfg.model/cfg.data. See regrex.experiments.inference.InferenceExperiment.
        InferenceExperiment(cfg, model=model, sequences=seq_data).run()
    else:
        msg = f"Unknown task: {task!r}. Valid tasks: embeddings, predict"
        logger.error(msg)
        raise ValueError(msg)

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
