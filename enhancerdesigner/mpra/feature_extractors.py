from torch import nn
from einops.layers.torch import Rearrange

from borzoi_pytorch import Borzoi
from enformer_pytorch import from_pretrained
from alphagenome_pytorch import AlphaGenome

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
        gtca/alphagenome_pytorch — encoder (dna_embedder + down_blocks), output_dim=1536
    """
    if name == "enformer":
        enformer = from_pretrained('EleutherAI/enformer-official-rough')

        enformer_conv = nn.Sequential(
            Rearrange('b l c -> b c l'),   # (B, L, 4) → (B, 4, L) for Conv1d
            enformer.stem,
            enformer.conv_tower,           # out: (B, 1536, bins)
            nn.AdaptiveAvgPool1d(1),       # (B, 1536, 1)
            Rearrange('b c 1 -> b c'),     # (B, 1536)
        )
        enformer_conv.output_dim = 1536

        feature_extractor = enformer_conv
    elif name == "borzoi":
        borzoi = Borzoi.from_pretrained('johahi/borzoi-replicate-0')

        # Borzoi conv tower (channels-first internally):
        #   (B, L, 4) -[rearrange]→ (B, 4, L)
        #   -[conv_dna]→ (B, 512, L/2)          conv k=15 + MaxPool
        #   -[res_tower]→ (B, 1280, L/32)        5 ConvBlocks w/ 4 pools
        #   -[unet1]→ (B, dim, L/64)             pool + ConvBlock 1280→dim
        #   -[pool]→ (B, dim, 1)
        #   -[rearrange]→ (B, dim)
        borzoi_conv = nn.Sequential(
            Rearrange('b l c -> b c l'),   # (B, L, 4) → (B, 4, L)  — matches Enformer input convention
            borzoi.conv_dna,
            borzoi.res_tower,
            borzoi.unet1,
            nn.AdaptiveAvgPool1d(1),       # (B, dim, 1)
            Rearrange('b c 1 -> b c'),     # (B, dim)
        )
        borzoi_conv.output_dim = borzoi.config.dim

        feature_extractor = borzoi_conv
    elif name == "alphagenome":
        alphagenome = AlphaGenome.from_pretrained('gtca/alphagenome_pytorch')
        
        # AlphaGenome encoder tower (from github.com/genomicsxai/alphagenome-pytorch):
        #   (B, L, 4) -[rearrange]→ (B, 4, L)
        #   -[encoder: dna_embedder + pool + down_blocks]→ (B, 1536, L/128)
        #   -[pool]→ (B, 1536, 1)
        #   -[rearrange]→ (B, 1536)
        alphagenome_conv = nn.Sequential(
            Rearrange('b l c -> b c l'),   # (B, L, 4) → (B, 4, L)
            alphagenome.encoder,
            nn.AdaptiveAvgPool1d(1),       # (B, 1536, 1)
            Rearrange('b c 1 -> b c'),     # (B, 1536)
        )
        alphagenome_conv.output_dim = 1536
        
        feature_extractor = alphagenome_conv
    else:
        raise ValueError(f"Unsupported feature extractor name: {name}")

    return feature_extractor


