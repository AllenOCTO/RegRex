"""
Enformer wrapper for single-species training (Mode 1).
"""

import torch
import torch.nn as nn
from enformer_pytorch import Enformer


class EnformerSingleSpecies(nn.Module):
    """
    Mode 1: Single-species Enformer wrapper.

    Wraps enformer-pytorch for simple single-head training.
    """

    def __init__(
        self,
        dim: int = 1536,
        depth: int = 11,
        heads: int = 8,
        num_tracks: int = 5313,
        target_length: int = 896,
        dropout_rate: float = 0.4,
        use_checkpointing: bool = False,
    ):
        super().__init__()

        self.model = Enformer.from_hparams(
            dim=dim,
            depth=depth,
            heads=heads,
            output_heads={"human": num_tracks},  # Single head
            target_length=target_length,
            dropout_rate=dropout_rate,
            use_checkpointing=use_checkpointing,
        )

        self.num_tracks = num_tracks
        self.target_length = target_length

    def forward(self, seq, target=None, mask=None):
        """
        Args:
            seq: [B, L] int64 indices (A=0, C=1, G=2, T=3, N=4)
            target: [B, T, F] float32 (optional, for training)
            mask: [B, T, F] float32 (optional, coverage mask)

        Returns:
            If target is None: predictions [B, T, F]
            If target is provided: loss (scalar)
        """
        if target is None:
            # Inference mode
            output = self.model(seq)
            return output["human"]
        else:
            # Training mode with Poisson loss
            # enformer-pytorch expects [B, L] seq and [B, T, F] target
            # It returns loss directly when target is provided

            # Remove batch dimension for enformer-pytorch API
            # (it expects unbatched target for loss calculation)
            losses = []
            for i in range(seq.size(0)):
                seq_i = seq[i]  # [L]
                target_i = target[i]  # [T, F]
                mask_i = mask[i] if mask is not None else None  # [T, F]

                # Apply mask to target (zero out missing data)
                if mask_i is not None:
                    target_i = target_i * mask_i

                # Get loss from enformer (built-in Poisson loss)
                loss_i = self.model(
                    seq_i,
                    head="human",
                    target=target_i,
                )
                losses.append(loss_i)

            # Average losses across batch
            loss = torch.stack(losses).mean()
            return loss

    def predict(self, seq):
        """Convenience method for inference."""
        with torch.no_grad():
            return self.forward(seq)


def create_model(
    num_tracks: int,
    dim: int = 1536,
    depth: int = 11,
    heads: int = 8,
    target_length: int = 896,
    dropout_rate: float = 0.4,
    use_checkpointing: bool = False,
):
    """
    Factory function to create model.
    """
    return EnformerSingleSpecies(
        dim=dim,
        depth=depth,
        heads=heads,
        num_tracks=num_tracks,
        target_length=target_length,
        dropout_rate=dropout_rate,
        use_checkpointing=use_checkpointing,
    )
