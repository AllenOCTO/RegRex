"""Tests for EnformerDecimaWrapper and AlphaGenomeDecimaWrapper."""

import sys
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from enhancerdesigner.models.base import BaseModel

# ---------------------------------------------------------------------------
# Minimal stubs for enformer_pytorch and alphagenome_pytorch
# ---------------------------------------------------------------------------


class _MockEnformerTrunk(nn.Module):
    """Simulates the Enformer trunk: returns (B, 8, 3072) channels-last embeddings."""

    def __init__(self):
        super().__init__()
        # Replicate the stem[0] structure: Conv1d(4, 768, 15, padding=7)
        self.stem = nn.Sequential(nn.Conv1d(4, 768, kernel_size=15, padding=7))
        self.conv_tower = nn.Identity()
        self.transformer = nn.Identity()
        self.crop_final = nn.Identity()
        self.final_pointwise = nn.Identity()
        self._heads = nn.ModuleDict({"human": nn.Linear(3072, 1)})

    def forward(self, x, return_only_embeddings=False, **kwargs):
        # x: (B, L, 4|5) channels-last
        # Return (B, 8, 3072) regardless of input length (global pool will handle it)
        B = x.shape[0]
        emb = torch.zeros(B, 8, 3072, dtype=x.dtype, device=x.device)
        if x.requires_grad:
            emb = emb + 0 * x.sum()
        if return_only_embeddings:
            return emb
        return {"human": emb.mean(dim=1).unsqueeze(1)}

    # mimic from_hparams classmethod
    @classmethod
    def from_hparams(cls, **kwargs):
        return cls()


class _MockAlphaGenomeTrunk(nn.Module):
    """Simulates the AlphaGenome model: returns embeddings_128bp (B, 8, 3072)."""

    def __init__(self, num_organisms=2, gradient_checkpointing=False):
        super().__init__()
        self.encoder = _MockEncoder()
        self.organism_embed = nn.Embedding(num_organisms, 32)
        self.tower = nn.Identity()
        self.decoder = nn.Identity()
        self.heads = nn.ModuleDict()

    def forward(self, x, org_idx, embeddings_only=False, return_embeddings=False, channels_last=True, **kwargs):
        B = x.shape[0]
        emb = torch.zeros(B, 8, 3072, dtype=x.dtype, device=x.device)
        if x.requires_grad:
            emb = emb + 0 * x.sum()
        return {"embeddings_128bp": emb, "embeddings_1bp": emb}


class _MockEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.dna_embedder = _MockDnaEmbedder()


class _MockDnaEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 768, kernel_size=15, padding="same")


@pytest.fixture(autouse=True)
def mock_backbones():
    """Patch enformer_pytorch and alphagenome_pytorch with lightweight stubs."""
    enformer_mod = MagicMock()
    enformer_mod.Enformer = _MockEnformerTrunk

    alphagenome_mod = MagicMock()
    alphagenome_mod.AlphaGenome = _MockAlphaGenomeTrunk

    with patch.dict(
        sys.modules,
        {
            "enformer_pytorch": enformer_mod,
            "alphagenome_pytorch": alphagenome_mod,
        },
    ):
        yield


from enhancerdesigner.models.decima import (  # noqa: E402
    AlphaGenomeDecimaWrapper,
    EnformerDecimaWrapper,
    _expand_input_conv_for_mask,
    create_alphagenome_decima,
    create_enformer_decima,
)

# ---------------------------------------------------------------------------
# Shared utility
# ---------------------------------------------------------------------------


class TestExpandInputConvForMask:
    def test_expands_weight_to_5_channels(self):
        conv = nn.Conv1d(4, 64, kernel_size=15, padding=7)
        original_weight = conv.weight.data.clone()
        _expand_input_conv_for_mask(conv)
        assert conv.weight.shape == (64, 5, 15)
        # Original channels preserved
        torch.testing.assert_close(conv.weight.data[:, :4, :], original_weight)

    def test_new_channel_initialised_to_zero(self):
        conv = nn.Conv1d(4, 64, kernel_size=15, padding=7)
        _expand_input_conv_for_mask(conv)
        torch.testing.assert_close(
            conv.weight.data[:, 4, :],
            torch.zeros(64, 15),
        )


# ---------------------------------------------------------------------------
# EnformerDecimaWrapper
# ---------------------------------------------------------------------------


class TestEnformerDecimaWrapper:
    def _make(self, n_tasks=10, mask=True):
        return EnformerDecimaWrapper(n_tasks=n_tasks, mask=mask, input_length=196_608)

    def test_inherits_base_model(self):
        assert isinstance(self._make(), BaseModel)

    def test_stem_expanded_to_5_channels_when_mask_true(self):
        w = self._make(mask=True)
        assert w.model.stem[0].weight.shape[1] == 5

    def test_stem_unchanged_when_mask_false(self):
        w = self._make(mask=False)
        assert w.model.stem[0].weight.shape[1] == 4

    def test_output_bins_is_one(self):
        assert self._make().output_bins == 1

    def test_bin_size_equals_input_length(self):
        w = self._make()
        assert w.bin_size == w.input_length

    def test_forward_integer_input_shape(self):
        w = self._make(n_tasks=15)
        x = torch.randint(0, 4, (2, 100))
        out = w(x)
        assert out.shape == (2, 1, 15)

    def test_forward_with_gene_mask_shape(self):
        w = self._make(n_tasks=15)
        x = torch.randint(0, 4, (2, 100))
        gene_mask = torch.zeros(2, 100)
        gene_mask[:, 20:80] = 1.0
        out = w(x, gene_mask=gene_mask)
        assert out.shape == (2, 1, 15)

    def test_forward_onehot_shape(self):
        w = self._make(n_tasks=15)
        x = torch.zeros(2, 100, 4)
        x[:, :, 0] = 1.0
        out = w.forward_onehot(x)
        assert out.shape == (2, 1, 15)

    def test_forward_onehot_gradient_flow(self):
        """forward_onehot must preserve gradients for design path."""
        w = self._make(n_tasks=5)
        x = torch.zeros(1, 100, 4, requires_grad=True)
        x.data[:, :, 0] = 1.0
        out = w.forward_onehot(x)
        out.sum().backward()
        assert x.grad is not None

    def test_freezing_structure_keys(self):
        w = self._make()
        keys = set(w.freezing_structure.keys())
        assert {"backbone", "conv_tower", "transformer", "head"} <= keys

    def test_freezing_structure_head_is_head(self):
        w = self._make()
        assert "head" in w.freezing_structure["head"]

    def test_target_names_settable(self):
        w = self._make()
        w.target_names = ["a", "b"]
        assert w.target_names == ["a", "b"]

    def test_create_enformer_decima_factory(self):
        names = [f"cell_{i}" for i in range(8)]
        w = create_enformer_decima(target_names=names, mask=True)
        assert isinstance(w, EnformerDecimaWrapper)
        assert w._n_tasks == 8
        assert w.target_names == names

    def test_create_enformer_decima_requires_names_or_n_tasks(self):
        with pytest.raises(ValueError, match="n_tasks.*target_names"):
            create_enformer_decima(target_names=None, n_tasks=None)


# ---------------------------------------------------------------------------
# AlphaGenomeDecimaWrapper
# ---------------------------------------------------------------------------


class TestAlphaGenomeDecimaWrapper:
    def _make(self, n_tasks=10, mask=True):
        return AlphaGenomeDecimaWrapper(n_tasks=n_tasks, mask=mask, input_length=524_288)

    def test_inherits_base_model(self):
        assert isinstance(self._make(), BaseModel)

    def test_conv1_expanded_to_5_channels_when_mask_true(self):
        w = self._make(mask=True)
        assert w.model.encoder.dna_embedder.conv1.weight.shape[1] == 5

    def test_conv1_unchanged_when_mask_false(self):
        w = self._make(mask=False)
        assert w.model.encoder.dna_embedder.conv1.weight.shape[1] == 4

    def test_output_bins_is_one(self):
        assert self._make().output_bins == 1

    def test_bin_size_equals_input_length(self):
        w = self._make()
        assert w.bin_size == w.input_length

    def test_forward_integer_input_shape(self):
        w = self._make(n_tasks=15)
        x = torch.randint(0, 4, (2, 100))
        out = w(x)
        assert out.shape == (2, 1, 15)

    def test_forward_with_gene_mask_shape(self):
        w = self._make(n_tasks=15)
        x = torch.randint(0, 4, (2, 100))
        gene_mask = torch.zeros(2, 100)
        gene_mask[:, 20:80] = 1.0
        out = w(x, gene_mask=gene_mask)
        assert out.shape == (2, 1, 15)

    def test_forward_onehot_shape(self):
        w = self._make(n_tasks=15)
        x = torch.zeros(2, 100, 4)
        x[:, :, 0] = 1.0
        out = w.forward_onehot(x)
        assert out.shape == (2, 1, 15)

    def test_forward_onehot_gradient_flow(self):
        """forward_onehot must preserve gradients for design path."""
        w = self._make(n_tasks=5)
        x = torch.zeros(1, 100, 4, requires_grad=True)
        x.data[:, :, 0] = 1.0
        out = w.forward_onehot(x)
        out.sum().backward()
        assert x.grad is not None

    def test_organism_index_stored(self):
        w = AlphaGenomeDecimaWrapper(n_tasks=5, organism_index=1)
        assert w.organism_index == 1

    def test_freezing_structure_keys(self):
        w = self._make()
        keys = set(w.freezing_structure.keys())
        assert {"backbone", "conv_tower", "transformer", "head"} <= keys

    def test_freezing_structure_head_is_head(self):
        w = self._make()
        assert "head" in w.freezing_structure["head"]

    def test_create_alphagenome_decima_factory(self):
        names = [f"cell_{i}" for i in range(12)]
        w = create_alphagenome_decima(target_names=names, mask=True, organism_index=0)
        assert isinstance(w, AlphaGenomeDecimaWrapper)
        assert w._n_tasks == 12
        assert w.target_names == names

    def test_create_alphagenome_decima_requires_names_or_n_tasks(self):
        with pytest.raises(ValueError, match="n_tasks.*target_names"):
            create_alphagenome_decima(target_names=None, n_tasks=None)
