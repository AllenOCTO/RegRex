"""
Model wrappers for interpretability analysis.

Handles different model architectures and tensor format conversions
for compatibility with tangermeme tools.
"""

import torch
import torch.nn as nn
from typing import Any
from omegaconf import DictConfig

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class EnformerWrapper(nn.Module):
    """
    Wrapper for Enformer-based models to work with tangermeme.
    
    Handles tensor transposition and gradient checkpointing settings.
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
    
    def _disable_checkpointing(self):
        """Disable gradient checkpointing for interpretability."""
        logger.info("Disabling gradient checkpointing for interpretability...")
        
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'enformer'):
            enformer = self.model.model.enformer
            if hasattr(enformer, 'use_checkpointing'):
                enformer.use_checkpointing = False
                logger.info("  - Disabled use_checkpointing on Enformer")
            
            # Also disable checkpointing in transformer blocks if they exist
            if hasattr(enformer, '_trunk') and hasattr(enformer._trunk, '_transformer'):
                for i, block in enumerate(enformer._trunk._transformer):
                    if hasattr(block, 'use_checkpointing'):
                        block.use_checkpointing = False
                        
            logger.info("  - Gradient checkpointing fully disabled")
    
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


def load_model_from_checkpoint(checkpoint_path: str, model_config: DictConfig, device: str = "cpu"):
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
    base_model = model_class.load_from_checkpoint(
        checkpoint_path,
        weights_only=False
    )
    base_model.eval()
    
    # Wrap model if needed
    if model_config.get("requires_wrapper", False):
        logger.info("Wrapping model for interpretability...")
        model = EnformerWrapper(base_model, model_config.wrapper)
    else:
        model = base_model
    
    model.eval()
    model = model.to(device)
    
    logger.info(f"Model loaded successfully. Using device: {device}")
    
    return model
