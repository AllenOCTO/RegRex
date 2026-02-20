"""
Lightning module for DilatedCNN — thin backward-compatible shim.

New code should use ``BaseLightningModule(model_name='dilated_cnn', ...)`` directly.
This file exists so that existing imports and old checkpoints keep working.
"""

from typing import Literal

from enhancerdesigner.models.lightning_module import BaseLightningModule
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class DilatedCNNLightningModule(BaseLightningModule):
    """Backward-compatible alias for ``BaseLightningModule(model_name='dilated_cnn')``."""

    def __init__(
        self,
        mode: Literal["single-species", "multi-species", "cross-species"],
        species: str | list[str],
        target_names: list[str] | dict[str, list[str]],
        model_config: dict,
        optimizer_config: dict,
        scheduler_config: dict,
        loss_fn_config: dict,
        learning_rate: float,
    ):
        super().__init__(
            mode=mode,
            species=species,
            target_names=target_names,
            model_config=model_config,
            optimizer_config=optimizer_config,
            scheduler_config=scheduler_config,
            loss_fn_config=loss_fn_config,
            learning_rate=learning_rate,
            model_name="dilated_cnn",
        )
