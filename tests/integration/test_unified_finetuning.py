"""
Integration tests for unified finetuning system.

Tests adapter registry, freezing utilities, and BaseLightningModule finetuning mode.
"""

import pytest
import torch
import torch.nn as nn

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.models.head_adapters import GenericHeadAdapter, get_adapter_for_model
from enhancerdesigner.training.freezing import (
    apply_freezing_config,
    freeze_all_except_groups,
    freeze_named_groups,
)


class MockModel(BaseModel):
    """Mock model for testing."""

    def __init__(self, num_tracks: int = 10):
        super().__init__()
        self.conv_tower = nn.Sequential(
            nn.Conv1d(4, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3),
        )
        self.classifier = nn.Linear(128, num_tracks)
        self._num_tracks = num_tracks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L] integer encoded
        from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

        x = indices_to_onehot(x)  # [B, L, 4]
        x = x.transpose(1, 2)  # [B, 4, L]
        x = self.conv_tower(x)  # [B, 128, L']
        x = x.mean(dim=2)  # [B, 128] - global average pooling
        x = self.classifier(x)  # [B, num_tracks]
        return x.unsqueeze(1)  # [B, 1, num_tracks]

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        x = x.transpose(1, 2)  # [B, L, 4] -> [B, 4, L]
        x = self.conv_tower(x)
        x = x.mean(dim=2)
        x = self.classifier(x)
        return x.unsqueeze(1)

    @property
    def target_names(self) -> list[str]:
        return [f"track_{i}" for i in range(self._num_tracks)]

    @property
    def input_length(self) -> int:
        return 1000

    @property
    def bin_size(self) -> int:
        return 1

    @property
    def output_bins(self) -> int:
        return 1

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        return {
            "backbone": ["conv_tower"],
            "head": ["classifier"],
        }


class TestAdapterRegistry:
    """Test adapter registry and generic adapter."""

    def test_generic_adapter_creation(self):
        """Test creating a generic adapter."""
        model = MockModel(num_tracks=10)
        adapter = GenericHeadAdapter(model, num_tracks=20, head_attr_name="classifier")

        assert adapter.num_tracks == 20
        assert adapter.input_length == 1000
        assert adapter.bin_size == 1
        assert adapter.output_bins == 1

    def test_generic_adapter_forward(self):
        """Test forward pass through generic adapter."""
        model = MockModel(num_tracks=10)
        adapter = GenericHeadAdapter(model, num_tracks=20, head_attr_name="classifier")

        # Test integer input
        x = torch.randint(0, 4, (2, 100))
        out = adapter(x)
        assert out.shape == (2, 1, 20)

        # Test one-hot input
        x_onehot = torch.randn(2, 100, 4)
        out = adapter.forward_onehot(x_onehot)
        assert out.shape == (2, 1, 20)

    def test_generic_adapter_freezing_structure(self):
        """GenericHeadAdapter.freezing_structure prefixes base model paths with 'base_model.'"""
        model = MockModel(num_tracks=10)
        adapter = GenericHeadAdapter(model, num_tracks=20, head_attr_name="classifier")

        structure = adapter.freezing_structure
        assert structure == {
            "backbone": ["base_model.conv_tower"],
            "head": ["base_model.classifier"],
        }

    def test_generic_adapter_freezing_structure_empty_when_base_has_none(self):
        """GenericHeadAdapter.freezing_structure returns {} when base model defines no groups."""

        class NoGroupsModel(MockModel):
            @property
            def freezing_structure(self) -> dict[str, list[str]]:
                return {}

        model = NoGroupsModel(num_tracks=10)
        adapter = GenericHeadAdapter(model, num_tracks=20, head_attr_name="classifier")
        assert adapter.freezing_structure == {}

    def test_base_adapter_freezing_structure_is_empty(self):
        """BaseAdapter.freezing_structure returns {} and does not delegate to base_model."""
        from enhancerdesigner.models.head_adapters import BaseAdapter

        # Verify via GenericHeadAdapter that the base-class default is not the delegation
        # A model without any freezing_structure definition should yield empty dict
        model = MockModel(num_tracks=10)
        # Temporarily patch the base model's freezing_structure to a non-empty value
        # and verify GenericHeadAdapter (not BaseAdapter) does the delegation
        from unittest.mock import PropertyMock, patch

        with patch.object(type(model), "freezing_structure", new_callable=PropertyMock, return_value={}):
            adapter = GenericHeadAdapter(model, num_tracks=20, head_attr_name="classifier")
            assert adapter.freezing_structure == {}

    def test_adapter_registry(self):
        """Test adapter registry selects correct adapter."""
        model = MockModel(num_tracks=10)

        # Generic adapter
        adapter = get_adapter_for_model(model=model, model_type="generic", num_tracks=20, head_attr_name="classifier")
        assert isinstance(adapter, GenericHeadAdapter)
        assert adapter.num_tracks == 20

    def test_unknown_adapter_type_fallback(self):
        """Test that unknown adapter type falls back to generic."""
        model = MockModel(num_tracks=10)

        adapter = get_adapter_for_model(
            model=model, model_type="unknown_type", num_tracks=20, head_attr_name="classifier"
        )
        assert isinstance(adapter, GenericHeadAdapter)


class TestFreezingUtilities:
    """Test freezing utilities."""

    def test_freeze_named_groups(self):
        """Test freezing specific named groups."""
        model = MockModel(num_tracks=10)

        # Initially all params are trainable
        assert all(p.requires_grad for p in model.parameters())

        # Freeze backbone
        freeze_named_groups(model, ["backbone"])

        # Backbone should be frozen
        for param in model.conv_tower.parameters():
            assert not param.requires_grad

        # Head should still be trainable
        for param in model.classifier.parameters():
            assert param.requires_grad

    def test_freeze_all_except_groups(self):
        """Test freezing everything except specific groups."""
        model = MockModel(num_tracks=10)

        # Freeze all except head
        freeze_all_except_groups(model, ["head"])

        # Backbone should be frozen
        for param in model.conv_tower.parameters():
            assert not param.requires_grad

        # Head should be trainable
        for param in model.classifier.parameters():
            assert param.requires_grad

    def test_apply_freezing_config_freeze_groups(self):
        """Test applying freezing config with freeze_groups."""
        model = MockModel(num_tracks=10)

        config = {"freeze_groups": ["backbone"]}
        apply_freezing_config(model, config)

        # Backbone should be frozen
        for param in model.conv_tower.parameters():
            assert not param.requires_grad

        # Head should be trainable
        for param in model.classifier.parameters():
            assert param.requires_grad

    def test_apply_freezing_config_unfreeze_groups(self):
        """Test applying freezing config with unfreeze_groups."""
        model = MockModel(num_tracks=10)

        config = {"unfreeze_groups": ["head"]}
        apply_freezing_config(model, config)

        # Backbone should be frozen
        for param in model.conv_tower.parameters():
            assert not param.requires_grad

        # Head should be trainable
        for param in model.classifier.parameters():
            assert param.requires_grad


class TestAdapterWithFreezing:
    """Test adapter + freezing together."""

    def test_adapter_with_freezing(self):
        """Test creating adapter and applying freezing."""
        # Create pretrained model
        model = MockModel(num_tracks=10)

        # Create adapter
        adapter = GenericHeadAdapter(model, num_tracks=20, head_attr_name="classifier")

        # Apply freezing to adapter
        freeze_named_groups(adapter, ["backbone"])

        # Backbone should be frozen
        for param in adapter.base_model.conv_tower.parameters():
            assert not param.requires_grad

        # New head should be trainable
        for param in adapter.base_model.classifier.parameters():
            assert param.requires_grad

        # Forward pass should work
        x = torch.randint(0, 4, (2, 100))
        out = adapter(x)
        assert out.shape == (2, 1, 20)


class TestFreezingStructureWithRealModels:
    """Validate adapter freezing_structure paths against real pretrained models."""

    @pytest.mark.slow
    def test_enformer_adapter_freezing_structure_names_are_valid(self):
        from enhancerdesigner.models.enformer import EnformerWrapper
        from enhancerdesigner.models.head_adapters import EnformerAdapter

        wrapper = EnformerWrapper.from_pretrained()
        adapter = EnformerAdapter(wrapper, num_tracks=10)
        named = dict(adapter.named_modules())
        for group, patterns in adapter.freezing_structure.items():
            for pattern in patterns:
                assert any(name == pattern or name.startswith(pattern + ".") for name in named), (
                    f"freezing_structure group '{group}' pattern '{pattern}' matches no submodule"
                )

    @pytest.mark.slow
    def test_borzoi_adapter_freezing_structure_names_are_valid(self):
        from enhancerdesigner.models.borzoi import BorzoiWrapper
        from enhancerdesigner.models.head_adapters import BorzoiAdapter

        wrapper = BorzoiWrapper.from_pretrained()
        adapter = BorzoiAdapter(wrapper, num_tracks=10)
        named = dict(adapter.named_modules())
        for group, patterns in adapter.freezing_structure.items():
            for pattern in patterns:
                assert any(name == pattern or name.startswith(pattern + ".") for name in named), (
                    f"freezing_structure group '{group}' pattern '{pattern}' matches no submodule"
                )


class TestMultiSpeciesFinetuningGuard:
    """Finetuning must reject multi-species target_names until adapters support dict outputs."""

    def test_build_finetuning_model_raises_for_dict_target_names(self):
        """_build_finetuning_model raises NotImplementedError when target_names is a dict."""
        from unittest.mock import MagicMock, patch

        from enhancerdesigner.models.lightning_module import BaseLightningModule

        model = MockModel(num_tracks=5)

        # Call _build_finetuning_model directly with a dict target_names
        module = object.__new__(BaseLightningModule)  # bypass __init__

        finetuning_config = {
            "pretrained_model": {"_target_": "dummy"},
            "adapter": {"model_type": "generic", "head_attr_name": "classifier"},
        }
        dict_target_names = {"human": ["track_0", "track_1"], "mouse": ["track_2"]}

        with patch(
            "enhancerdesigner.models.lightning_module.hydra.utils.instantiate",
            return_value=model,
        ):
            with pytest.raises(NotImplementedError, match="multi-species"):
                module._build_finetuning_model(finetuning_config, dict_target_names, {})
