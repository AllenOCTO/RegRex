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


def create_model(species_list: list[str], num_tracks: list[int], **model_config) -> EnformerWrapper:
    """Create model with appropriate heads for training mode."""
    logger.debug(f"Creating Enformer model for species: {species_list}")
    logger.debug(f"Number of tracks: {num_tracks}")
    if len(species_list) == 1:
        output_heads = {"head": num_tracks}
    else:
        if len(num_tracks) == 1:
            num_tracks = num_tracks * len(species_list)
            logger.debug(f"Broadcasted num_tracks to: {num_tracks}")
        elif len(num_tracks) != len(species_list):
            msg = f"num_tracks length {len(num_tracks)} does not match species_list length {len(species_list)}"
            logger.error(msg)
            raise ValueError(msg)

        output_heads = dict(zip(species_list, num_tracks, strict=False))
        logger.debug(f"Output heads for multi-species: {output_heads}")

    return EnformerWrapper(output_heads=output_heads, **model_config)
