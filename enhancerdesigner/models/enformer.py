"""
Enformer wrapper for single-species training (Mode 1).
"""

from pathlib import Path

import torch
import torch.nn as nn
from enformer_pytorch import Enformer, from_pretrained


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
        from_pretrained: bool = False,
        pretrained_name: str = "EleutherAI/enformer-official-rough",
        **enformer_kwargs,
    ):
        super().__init__()

        self.output_heads = output_heads
        self.is_single_head = len(output_heads) == 1
        self.target_names = None  # to be set later

        if from_pretrained:
            logger.info(f"Loading pretrained Enformer: {pretrained_name}")
            self.model = from_pretrained(
                pretrained_name,
                output_heads=output_heads,
                **enformer_kwargs,
            )
        else:
            logger.info("Initializing Enformer from scratch")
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
        Enformer.from_hparams expects [B, L, 4]
        """
        #print(">>> FORWARD ENTRY SHAPE:", seq.shape)

        if seq.dim() != 3:
            raise RuntimeError(f"Expected 3D tensor, got {seq.shape}")

        # If channels-first, convert to channels-last
        if seq.shape[1] == 4:
            seq = seq.permute(0, 2, 1)  # [B, L, 4]

        #print(">>> FORWARD FINAL SHAPE:", seq.shape)
        assert seq.shape[-1] == 4

        output = self.model(seq)

        if self.is_single_head:
            return next(iter(output.values()))

        return output

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
        strict: bool = True,
    ):
        """
        Load model from checkpoint for inference/evaluation.

        Args:
            checkpoint_path: Path to checkpoint file
            device: Device to load model on
            strict: Whether to strictly enforce state dict keys

        Returns:
            EnformerWrapper instance with loaded weights
        """
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Extract config to reconstruct model
        config = checkpoint.get("config", {})
        model_config = config.get("model", {})

        # Reconstruct output heads from checkpoint
        # Option 1: If saved in checkpoint
        if "output_heads" in checkpoint:
            output_heads = checkpoint["output_heads"]
        # Option 2: Infer from state dict
        else:
            output_heads = cls._infer_output_heads(checkpoint["model_state_dict"])

        # Create model instance
        model = cls(output_heads=output_heads, **model_config)

        # Load weights
        model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
        model.to(device)
        model.eval()

        logger.info(f"Loaded model from {checkpoint_path}")
        logger.info(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
        logger.info(f"  Val loss: {checkpoint.get('val_loss', 'unknown')}")

        return model

    @staticmethod
    def _infer_output_heads(state_dict: dict) -> dict[str, int]:
        """Infer output_heads structure from state dict."""
        output_heads = {}
        for key in state_dict.keys():
            if key.startswith("model._to_heads."):
                # e.g., "model._to_heads.human.weight" -> "human"
                head_name = key.split(".")[2]
                if head_name not in output_heads:
                    # Get number of output features from weight shape
                    output_heads[head_name] = state_dict[key].shape[0]
        return output_heads


def create_model(
    species_list: list[str], target_names: list[str] | dict[str, list[str]], **model_config
) -> EnformerWrapper:
    """Create model with appropriate heads for training mode."""
    logger.debug(f"Creating Enformer model for species: {species_list}")
    logger.debug(f"Target names: {target_names}")

    # Normalize target_names to always be a dict for consistency
    if len(species_list) == 1:
        output_heads = {"head": len(target_names)}
    else:
        # check if all species in species_list are in target_names
        missing_species = set(species_list) - set(target_names.keys())
        assert not missing_species, (
            f"Species {missing_species} not found in target_names"
        )
        output_heads = {species: len(target_names[species]) for species in species_list}
        logger.debug(f"Output heads for multi-species: {output_heads}")

    ew = EnformerWrapper(output_heads=output_heads, **model_config)

    # Always store as dict for consistent access
    ew.target_names = target_names

    return ew
