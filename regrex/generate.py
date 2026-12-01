"""
Main script for sequence generation using Ledidi optimization.

Sequence providers, generator classes and models are configured separately.
"""

import hydra
import lightning as L
import wandb
from dotenv import load_dotenv
from omegaconf import DictConfig, ListConfig, OmegaConf

from regrex._config import _config_path
from regrex.generating._record import canonical_config
from regrex.generating._upload_consent import checked_upload_sequences, wandb_capture_settings, wandb_run_config
from regrex.models.model_factory import build_model_from_config
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__, level="DEBUG")


def _detached_generator_config(cfg: DictConfig) -> DictConfig:
    """Resolve the generator subtree against the config root and drop `models`.

    `cfg.generator` may hold absolute interpolations (`${fill}`, `${seed}`)
    and Hydra resolvers (`${hydra:runtime.output_dir}`). Both need the live
    config root and the active Hydra job, so resolution happens here, while the
    subtree is still attached and the job is still running, rather than inside
    `instantiate`.

    `models` is excluded because the oracle models are instantiated separately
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


def _upload_sequences(cfg: DictConfig) -> bool:
    """Read the run's sequence-upload consent from `logger.upload_sequences`.

    Absent means `False`, so configurations written before the field existed
    still compose and upload nothing. The consent sits beside the W&B settings it
    qualifies, not in the generator: a second place to say it would let one
    silently override the other.
    """
    if "upload_sequences" in (cfg.get("generator") or {}):
        msg = (
            "generator.upload_sequences is not a setting; sequence-upload consent is "
            "logger.upload_sequences (for example logger.upload_sequences=true)."
        )
        logger.error(msg)
        raise ValueError(msg)
    logger_cfg = cfg.get("logger")
    if not logger_cfg:
        return False
    return checked_upload_sequences(logger_cfg.get("upload_sequences", False))


def _replayable_config(cfg: DictConfig) -> dict:
    """Resolve the run's own settings for the durable record.

    Hydra's `hydra` subtree is excluded: it is runtime bookkeeping rather than
    the scientific settings, and resolving it outside a sweep fails on
    `hydra.sweep.subdir`, which interpolates the job number a single run has
    never defined. Hydra already saves its own config under `.hydra/`.
    """
    own = OmegaConf.create({key: value for key, value in cfg.items() if key != "hydra"})
    return canonical_config(own)


@hydra.main(version_base=None, config_path=_config_path(), config_name="config_generate")
def main(cfg: DictConfig):
    """Run one sequence-generation job from the composed config."""
    load_dotenv()

    # Seed every source of randomness in the run: sequence providers, design fill,
    # Ledidi's initial weights and its Gumbel-softmax sampling all draw from here.
    L.seed_everything(cfg.seed, workers=True)

    # Print configuration
    logger.info("Configuration:")
    logger.info(OmegaConf.to_yaml(cfg))

    # Checked before W&B starts, so a malformed consent never creates a cloud run.
    upload_sequences = _upload_sequences(cfg)

    # Initialize W&B logging if configured
    wandb_logger = None
    if cfg.get("logger"):
        logger.info("Initializing W&B logging...")
        resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
        wandb_logger = wandb.init(
            # null keeps W&B's default: WANDB_ENTITY if set, else the account's default entity.
            entity=cfg.logger.get("entity"),
            project=cfg.logger.project,
            name=cfg.logger.name,
            config=wandb_run_config(resolved_cfg, upload_sequences=upload_sequences),  # type: ignore[arg-type]
            # Without consent, W&B's own capture (command line, console) is off too.
            settings=wandb.Settings(**wandb_capture_settings(upload_sequences)),
            reinit=True,
        )

    try:
        # Support two patterns for specifying the oracle model(s):
        #   1. Multi-model: a ``model`` list is embedded directly in the generator
        #      config (e.g. ``generator=ledidi_brain``).  Each element is
        #      instantiated separately and passed as a list to SequenceGenerator.
        #   2. Single-model (default): ``model`` is a top-level config group
        #      (e.g. ``model=enformer_pretrained``).
        gen_model_cfg = cfg.generator.get("models", None)
        if isinstance(gen_model_cfg, ListConfig):
            logger.info(f"Multi-model configuration detected ({len(gen_model_cfg)} models)...")
            models = [build_model_from_config(m) for m in gen_model_cfg]
            logger.info(f"Instantiated {len(models)} models: {[type(m).__name__ for m in models]}")
        else:
            # Create oracle model
            logger.info("Creating oracle model...")
            model = build_model_from_config(cfg.model)
            logger.info(f"Model type: {type(model).__name__}")
            models = [model]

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
            upload_sequences=upload_sequences,
        )
        # Assigned after instantiation, not passed as a kwarg: ``instantiate``
        # recurses into its arguments, and the recorded config still holds the
        # ``_target_`` entries it was composed from, which it would try to build.
        generator.run_config = _replayable_config(cfg)

        # Run generation workflow
        logger.info("Running generation workflow...")
        generator.generate()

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
