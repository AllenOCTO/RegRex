"""
Main script for sequence generation using Ledidi optimization.

This refactored script uses the new modular architecture with separate
sequence providers, generator classes, and configurable models.
"""

import hydra
import lightning as L
import torch
import wandb
from dotenv import load_dotenv
from omegaconf import DictConfig, ListConfig, OmegaConf

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__, level="DEBUG")


@hydra.main(version_base=None, config_path="../conf", config_name="config_generate")
def main(cfg: DictConfig):
    """Main generation function with new modular architecture."""
    load_dotenv()

    if cfg.get("seed") is not None:
        L.seed_everything(int(cfg.seed), workers=True)

    # Print configuration
    logger.info("Configuration:")
    logger.info(OmegaConf.to_yaml(cfg))

    # Initialize W&B logging if configured
    wandb_logger = None
    if cfg.get("logger"):
        logger.info("Initializing W&B logging...")
        resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
        wandb_logger = wandb.init(
            project=cfg.logger.project,
            name=cfg.logger.name,
            config=resolved_cfg,  # type: ignore[arg-type]
            reinit=True,
        )

    try:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        logger.info(f"Device: {device}")

        # Support two patterns for specifying the oracle model(s):
        #   1. Multi-model: a ``model`` list is embedded directly in the generator
        #      config (e.g. ``generator=ledidi_brain``).  Each element is
        #      instantiated separately and passed as a list to LedidiGenerator.
        #   2. Single-model (default): ``model`` is a top-level config group
        #      (e.g. ``model=enformer_pretrained``).
        gen_model_cfg = cfg.generator.get("models", None)
        if isinstance(gen_model_cfg, ListConfig):
            logger.info(f"Multi-model configuration detected ({len(gen_model_cfg)} models)...")
            models = [hydra.utils.instantiate(m).to(device) for m in gen_model_cfg]
            logger.info(f"Instantiated {len(models)} models: {[type(m).__name__ for m in models]}")
        else:
            # Create oracle model
            logger.info("Creating oracle model...")
            model = hydra.utils.instantiate(cfg.model)
            logger.info(f"Model type: {type(model).__name__}")
            models = [model.to(device)]

        # Instantiate sequence provider
        logger.info("Creating sequence provider...")
        sequence_provider = hydra.utils.instantiate(cfg.data)

        # Instantiate generator with all components
        logger.info("Creating generator...")
        # Strip "models" from the generator config in multi-model mode to avoid
        # Hydra instantiation conflicts; models are passed separately via kwarg.
        if isinstance(gen_model_cfg, ListConfig):
            generator_cfg = OmegaConf.masked_copy(cfg.generator, [k for k in cfg.generator if k != "models"])
        else:
            generator_cfg = cfg.generator

        generator = hydra.utils.instantiate(
            generator_cfg,
            models=models,
            sequence_provider=sequence_provider,
        )

        # Run generation workflow
        logger.info("Running generation workflow...")
        results = generator.generate()

        # Log results if W&B is configured
        if wandb_logger:
            logger.info("Logging results to W&B...")
            generator.log_results(results)

        logger.info("Generation workflow completed successfully!")

    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise
    finally:
        # Clean up W&B
        if wandb_logger:
            wandb.finish()


if __name__ == "__main__":
    main()
