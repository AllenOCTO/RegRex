"""
Main script for sequence generation using Ledidi optimization.

This refactored script uses the new modular architecture with separate
sequence providers, generator classes, and configurable models.
"""

import hydra
import torch
import wandb
from omegaconf import DictConfig, OmegaConf

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, level="DEBUG")


@hydra.main(version_base=None, config_path="../conf", config_name="config_generate")
def main(cfg: DictConfig):
    """Main generation function with new modular architecture."""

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
        # Create oracle model
        logger.info("Creating oracle model...")
        model = hydra.utils.instantiate(cfg.model)
        logger.info(f"Model type: {type(model).__name__}")
        # logger.debug(f"Model architecture:\n{model}")

        # move to gpu if available
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        logger.info(f"Moving model to device: {device}")
        model = model.to(device)

        # Instantiate sequence provider
        logger.info("Creating sequence provider...")
        sequence_provider = hydra.utils.instantiate(cfg.data)

        # Instantiate generator with all components
        logger.info("Creating generator...")
        generator = hydra.utils.instantiate(
            cfg.generator,
            model=model,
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
