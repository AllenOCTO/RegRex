"""
Main script for sequence generation using Ledidi optimization.

This refactored script uses the new modular architecture with separate
sequence providers, generator classes, and configurable models.
"""

import hydra
import torch
import wandb
from omegaconf import DictConfig, ListConfig, OmegaConf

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
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        logger.info(f"Device: {device}")

        # Support two patterns for specifying the oracle model(s):
        #   1. Multi-model: a ``model`` list is embedded directly in the generator
        #      config (e.g. ``generator=ledidi_brain``).  Each element is
        #      instantiated separately and passed as a list to LedidiGenerator.
        #   2. Single-model (default): ``model`` is a top-level config group
        #      (e.g. ``model=enformer_pretrained``).
        gen_model_cfg = cfg.generator.get("model", None)
        if isinstance(gen_model_cfg, ListConfig):
            logger.info(f"Multi-model configuration detected ({len(gen_model_cfg)} models)...")
            model = [hydra.utils.instantiate(m).to(device) for m in gen_model_cfg]
            logger.info(f"Instantiated {len(model)} models: {[type(m).__name__ for m in model]}")
        else:
            # Create oracle model
            logger.info("Creating oracle model...")
            model = hydra.utils.instantiate(cfg.model)
            logger.info(f"Model type: {type(model).__name__}")
            model = model.to(device)

        # Instantiate sequence provider
        logger.info("Creating sequence provider...")
        sequence_provider = hydra.utils.instantiate(cfg.data)

        # Instantiate generator with all components
        logger.info("Creating generator...")
        # In the multi-model case cfg.generator.model is a ListConfig whose items
        # carry _target_ keys.  Two problems arise if we pass cfg.generator as-is:
        #   1. Hydra's recursive instantiation tries attribute access on the ListConfig
        #      (to check for _target_), raising ConfigAttributeError.
        #   2. The already-instantiated `model` kwarg (Python list) would be merged
        #      with the config's ListConfig, causing an OmegaConf type conflict.
        # Fix: build a config that includes every key *except* "model", then pass
        # the already-instantiated models via the model= keyword argument.
        # Note: OmegaConf.masked_copy takes the keys to *keep*, so we invert the
        # exclusion by listing all keys except "model".
        if isinstance(gen_model_cfg, ListConfig):
            generator_cfg = OmegaConf.masked_copy(
                cfg.generator, [k for k in cfg.generator if k != "model"]
            )
        else:
            generator_cfg = cfg.generator
        generator = hydra.utils.instantiate(
            generator_cfg,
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
