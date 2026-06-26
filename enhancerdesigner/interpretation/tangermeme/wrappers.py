"""
Model wrappers for interpretability analysis.

Handles different model architectures and tensor format conversions
for compatibility with tangermeme tools.
"""

import torch
import torch.nn as nn
from omegaconf import DictConfig

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class TangermemeWrapper(nn.Module):
    """
    General wrapper for models to work with tangermeme.

    Handles tensor transposition and gradient checkpointing settings.
    Supports any model that implements ``disable_gradient_checkpointing()``.
    """

    def __init__(self, model: nn.Module, config: DictConfig):
        """
        Args:
            model: The base model to wrap
            config: Wrapper configuration from model config
        """
        super().__init__()
        self.model = model
        self.config = config

        # Disable gradient checkpointing if specified (incompatible with DeepLIFT/SHAP)
        if config.get("disable_checkpointing", True):
            self._disable_checkpointing()

    def _disable_checkpointing(self) -> None:
        """Disable gradient checkpointing by delegating to the model."""
        logger.info("Disabling gradient checkpointing for interpretability...")
        disable = getattr(self.model, "disable_gradient_checkpointing", None)
        if callable(disable):
            disable()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with tensor transposition.

        Args:
            x: Input tensor from tangermeme, shape (batch, 4, length)

        Returns:
            Model predictions
        """
        # tangermeme uses (batch, 4, length)
        # Enformer expects (batch, length, 4)
        if self.config.get("transpose_input", True):
            x = x.transpose(1, 2)  # (batch, length, 4)

        return self.model(x)


def load_model_for_tangermeme(checkpoint_path: str, model_config: DictConfig, device: str = "cpu") -> nn.Module:
    """
    Load a model from checkpoint and wrap it for interpretability.

    Args:
        checkpoint_path: Path to checkpoint file
        model_config: Model configuration from Hydra
        device: Device to load model on

    Returns:
        Wrapped model ready for interpretability analysis
    """
    import importlib

    logger.info(f"Loading checkpoint from: {checkpoint_path}")

    # Dynamically import model class
    module_path, class_name = model_config.model_class.rsplit(".", 1)
    module = importlib.import_module(module_path)
    model_class = getattr(module, class_name)

    # Load checkpoint with weights_only=False (PyTorch 2.6 compatibility for OmegaConf objects)
    base_model = model_class.load_from_checkpoint(checkpoint_path, weights_only=False)
    base_model.eval()

    # Wrap model if needed
    if model_config.get("requires_wrapper", False):
        logger.info("Wrapping model for interpretability...")
        model = TangermemeWrapper(base_model, model_config.wrapper)
    else:
        model = base_model

    model.eval()
    model = model.to(device)

    logger.info(f"Model loaded successfully. Using device: {device}")

    return model
