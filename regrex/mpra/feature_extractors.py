import torch
from alphagenome_pytorch import AlphaGenome
from borzoi_pytorch import Borzoi
from einops.layers.torch import Rearrange
from enformer_pytorch import from_pretrained
from huggingface_hub import hf_hub_download  # for AlphaGenome download
from torch import nn

ALPHAGENOME_DIM = 1536  # AlphaGenome encoder channel dim


class AlphaGenomeFeatureExtractor(nn.Module):
    """Wrap the AlphaGenome encoder to return a fixed-size embedding.

    The encoder maps ``(B, L, 4)`` one-hot input to ``(B, C, T)`` (channels-first,
    ``C=1536``, ``T`` positional bins at ~128 bp resolution) plus intermediates.

    Pooling:
        ``"mean"``    global average over bins -> ``(B, C)``; ``output_dim = C``.
        ``"flatten"`` keep positional resolution: center-crop/pad to ``n_bins`` bins
                      and flatten -> ``(B, C * n_bins)``; ``output_dim = C * n_bins``.
                      Matches the paper's flatten pooling (lentiMPRA 230 bp -> T=2).
    """

    def __init__(self, encoder: nn.Module, pooling: str = "mean", n_bins: int = 2) -> None:
        super().__init__()
        if pooling not in ("mean", "flatten"):
            raise ValueError(f"pooling must be 'mean' or 'flatten', got {pooling!r}")
        self.encoder = encoder
        self.pooling = pooling
        self.n_bins = n_bins
        self.output_dim = ALPHAGENOME_DIM if pooling == "mean" else ALPHAGENOME_DIM * n_bins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trunk, _ = self.encoder(x)  # (B, C, T)
        if self.pooling == "mean":
            return trunk.mean(dim=-1)  # (B, C)
        # flatten: center-crop or pad the bin axis to a fixed n_bins, then flatten
        b, c, t = trunk.shape
        n = self.n_bins
        if t > n:
            start = (t - n) // 2
            trunk = trunk[..., start : start + n]
        elif t < n:
            left = (n - t) // 2
            trunk = nn.functional.pad(trunk, (left, n - t - left))
        return trunk.reshape(b, c * n)  # (B, C * n_bins)


def get_feature_extractor(name: str, **kwargs) -> nn.Module:
    """
    Factory function for convolutional feature extractors from pre-trained seq2fun models.

    All returned extractors share a unified interface:
    - Input:  ``(B, L, 4)`` one-hot encoded sequence, channels-last (float)
    - Output: ``(B, output_dim)`` pooled embedding vector
    - Attribute ``output_dim: int`` on the returned module

    Supported models
    ----------------
    ``"enformer"``
        EleutherAI/enformer-official-rough — stem + conv tower, output_dim=1536
    ``"borzoi"``
        johahi/borzoi-replicate-0 — conv_dna + res_tower + unet1, output_dim=config.dim (1536 for johahi/borzoi-replicate-0)
    ``"alphagenome"``
        gtca/alphagenome_pytorch — encoder (dna_embedder + down_blocks). Accepts
        ``pooling`` ("mean" | "flatten") and ``n_bins`` kwargs; output_dim is 1536
        (mean) or ``1536 * n_bins`` (flatten).
    """
    if name == "enformer":
        enformer = from_pretrained("EleutherAI/enformer-official-rough")

        enformer_conv = nn.Sequential(
            Rearrange("b l c -> b c l"),  # (B, L, 4) → (B, 4, L) for Conv1d
            enformer.stem,
            enformer.conv_tower,  # out: (B, 1536, bins)
            nn.AdaptiveAvgPool1d(1),  # (B, 1536, 1)
            Rearrange("b c 1 -> b c"),  # (B, 1536)
        )
        enformer_conv.output_dim = 1536  # type: ignore[assignment]

        feature_extractor: nn.Module = enformer_conv
    elif name == "borzoi":
        borzoi = Borzoi.from_pretrained("johahi/borzoi-replicate-0")

        # Borzoi conv tower (channels-first internally):
        #   (B, L, 4) -[rearrange]→ (B, 4, L)
        #   -[conv_dna]→ (B, 512, L/2)          conv k=15 + MaxPool
        #   -[res_tower]→ (B, 1280, L/32)        5 ConvBlocks w/ 4 pools
        #   -[unet1]→ (B, dim, L/64)             pool + ConvBlock 1280→dim
        #   -[pool]→ (B, dim, 1)
        #   -[rearrange]→ (B, dim)
        borzoi_conv = nn.Sequential(
            Rearrange("b l c -> b c l"),  # (B, L, 4) → (B, 4, L)  — matches Enformer input convention
            borzoi.conv_dna,
            borzoi.res_tower,
            borzoi.unet1,
            nn.AdaptiveAvgPool1d(1),  # (B, dim, 1)
            Rearrange("b c 1 -> b c"),  # (B, dim)
        )
        borzoi_conv.output_dim = borzoi.config.dim

        feature_extractor = borzoi_conv
    elif name == "alphagenome":
        # Download weights from HuggingFace - from_pretrained expects a local path
        weights_path = hf_hub_download(
            repo_id="gtca/alphagenome_pytorch",
            filename="model_all_folds.safetensors",
        )
        alphagenome = AlphaGenome.from_pretrained(weights_path)
        feature_extractor = AlphaGenomeFeatureExtractor(
            alphagenome.encoder,
            pooling=kwargs.get("pooling", "mean"),
            n_bins=kwargs.get("n_bins", 2),
        )
    else:
        raise ValueError(f"Unsupported feature extractor name: {name}")

    return feature_extractor
