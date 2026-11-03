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

from regrex._config import _config_path
from regrex.generating._record import canonical_config
from regrex.models.model_factory import build_model_from_config
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__, level="DEBUG")


def _detached_generator_config(cfg: DictConfig) -> DictConfig:
    """Resolve the generator subtree against the config root and drop ``models``.

    ``cfg.generator`` may hold absolute interpolations (``${fill}``, ``${seed}``)
    and Hydra resolvers (``${hydra:runtime.output_dir}``). Both need the live
    config root and the active Hydra job, so resolution happens here, while the
    subtree is still attached and the job is still running, rather than inside
    ``instantiate``.

    ``models`` is excluded because the oracle models are instantiated separately
    and passed to the generator as a keyword argument; leaving the configs in
    place would build every model a second time.
    """
    # throw_on_missing keeps a mandatory value a hard error here instead of handing
    # the literal "???" to a constructor.
    resolved = OmegaConf.to_container(cfg.generator, resolve=True, throw_on_missing=True)
    if not isinstance(resolved, dict):
        msg = f"generator config must be a mapping, got {type(resolved).__name__}"
        logger.error(msg)
        raise TypeError(msg)
    return OmegaConf.create({key: value for key, value in resolved.items() if key != "models"})


def _replayable_config(cfg: DictConfig) -> dict:
    """Resolve the run's own settings for the durable record.

    Hydra's ``hydra`` subtree is excluded: it is runtime bookkeeping rather than
    the scientific settings, and resolving it outside a sweep fails on
    ``hydra.sweep.subdir``, which interpolates the job number a single run has
    never defined. Hydra already saves its own config under ``.hydra/``.
    """
    own = OmegaConf.create({key: value for key, value in cfg.items() if key != "hydra"})
    return canonical_config(own)


@hydra.main(version_base=None, config_path=_config_path(), config_name="config_generate")
def main(cfg: DictConfig):
    """Main generation function with new modular architecture."""
    load_dotenv()

    # Seed every source of randomness in the run: sequence providers, design fill,
    # Ledidi's initial weights and its Gumbel-softmax sampling all draw from here.
    L.seed_everything(cfg.seed, workers=True)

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
            models = [build_model_from_config(m).to(device) for m in gen_model_cfg]
            logger.info(f"Instantiated {len(models)} models: {[type(m).__name__ for m in models]}")
        else:
            # Create oracle model
            logger.info("Creating oracle model...")
            model = build_model_from_config(cfg.model)
            logger.info(f"Model type: {type(model).__name__}")
            models = [model.to(device)]

        # Instantiate sequence provider
        logger.info("Creating sequence provider...")
        sequence_provider = hydra.utils.instantiate(cfg.data)

        # Instantiate generator with all components
        logger.info("Creating generator...")
        generator_cfg = _detached_generator_config(cfg)

        generator = hydra.utils.instantiate(
            generator_cfg,
            models=models,
            sequence_provider=sequence_provider,
            seed=cfg.seed,
        )
        # Assigned after instantiation, not passed as a kwarg: ``instantiate``
        # recurses into its arguments, and the recorded config still holds the
        # ``_target_`` entries it was composed from, which it would try to build.
        generator.run_config = _replayable_config(cfg)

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
