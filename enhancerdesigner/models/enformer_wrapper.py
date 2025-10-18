"""
Enformer wrapper for single-species training (Mode 1).
"""

import torch.nn as nn
from enformer_pytorch import Enformer

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class EnformerWrapper(nn.Module):
    """
    Enformer wrapper that provides a consistent interface for both
    single-species and multi-species training modes.
    """

    def __init__(
        self,
        output_heads: dict[str, int],
        dim: int = 1536,
        depth: int = 11,
        heads: int = 8,
        dropout_rate: float = 0.4,
        use_checkpointing: bool = False,
        **enformer_kwargs,
    ):
        super().__init__()

        self.output_heads = output_heads
        self.is_single_head = len(output_heads) == 1
        self.target_names = None  # to be set later

        self.model = Enformer.from_hparams(
            dim=dim,
            depth=depth,
            heads=heads,
            output_heads=output_heads,
            dropout_rate=dropout_rate,
            use_checkpointing=use_checkpointing,
            **enformer_kwargs,
        )

    def forward(self, seq):
        """
        Unified interface for single/multi-species training.

        Returns:
            Single-species: [B, T, F] tensor
            Multi-species: dict[species, [B, T, F]]
        """
        output = self.model(seq)

        if self.is_single_head:
            return next(iter(output.values()))

        return output


def create_model(
    species_list: list[str], target_names: list[str] | dict[str, list[str]], **model_config
) -> EnformerWrapper:
    """Create model with appropriate heads for training mode."""
    logger.debug(f"Creating Enformer model for species: {species_list}")
    logger.debug(f"Target names: {target_names}")
    if len(species_list) == 1:
        output_heads = {"head": len(target_names)}
    else:
        output_heads = {species: len(target_names[species]) for species in species_list}
        logger.debug(f"Output heads for multi-species: {output_heads}")

    ew = EnformerWrapper(output_heads=output_heads, **model_config)

    ew.target_names = target_names

    return ew
