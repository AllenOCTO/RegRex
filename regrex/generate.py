"""
Thin Hydra CLI adapter for sequence generation using Ledidi optimization.

All orchestration (oracle-model/provider/generator instantiation, the W&B lifecycle, and
artifact wiring) lives in ``regrex.experiments.generation.run_generation``, reached here via
``regrex.experiments.generation.GenerationExperiment``. This module only composes the
Hydra config and prints it, matching the previous CLI's startup logging.
"""

import hydra
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

from regrex.experiments.generation import GenerationExperiment
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__, level="DEBUG")


@hydra.main(version_base=None, config_path="../conf", config_name="config_generate")
def main(cfg: DictConfig) -> None:
    """Run sequence generation for the composed Hydra config."""
    load_dotenv()

    logger.info("Configuration:")
    logger.info(OmegaConf.to_yaml(cfg))

    GenerationExperiment(cfg).run()


if __name__ == "__main__":
    main()
