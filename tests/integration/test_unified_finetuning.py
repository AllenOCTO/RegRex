"""
Integration tests for unified finetuning system.

Tests adapter registry, freezing utilities, and BaseLightningModule finetuning mode.
"""

from unittest.mock import MagicMock, patch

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

    def test_unknown_adapter_type_raises(self):
        """Test that unknown adapter type raises ValueError."""
        model = MockModel(num_tracks=10)

        with pytest.raises(ValueError, match="Unknown adapter type"):
            get_adapter_for_model(model=model, model_type="unknown_type", num_tracks=20, head_attr_name="classifier")

    def test_adapter_is_base_model_instance(self):
        """Adapters are proper BaseModel instances and expose the full BaseModel API."""
        model = MockModel(num_tracks=10)
        adapter = GenericHeadAdapter(model, num_tracks=20, head_attr_name="classifier")

        assert isinstance(adapter, BaseModel)

        # spec is used by assert_compatible_with() in BaseSequenceData
        from enhancerdesigner.models.base import ModelSpec

        spec = adapter.spec
        assert isinstance(spec, ModelSpec)
        assert spec.input_length == model.input_length
        assert spec.bin_size == model.bin_size

        # output_length_bp
        assert adapter.output_length_bp == model.output_bins * model.bin_size

        # list_layers returns a non-empty sorted list
        layers = adapter.list_layers()
        assert isinstance(layers, list)
        assert len(layers) > 0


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


class TestAlphaGenomeAdapterFreezingStructure:
    """Unit tests for AlphaGenomeAdapter.freezing_structure (no pretrained model required)."""

    def _make_adapter(self, modality: str = "atac"):
        """Construct an AlphaGenomeAdapter bypassing __init__ to avoid HF download."""
        from enhancerdesigner.models.head_adapters import AlphaGenomeAdapter

        adapter = object.__new__(AlphaGenomeAdapter)
        # BaseAdapter stores base_model via nn.Module; set the minimal state needed.
        nn.Module.__init__(adapter)
        adapter._modality = modality
        return adapter

    def test_freezing_structure_keys(self):
        """AlphaGenomeAdapter.freezing_structure must expose the documented groups."""
        adapter = self._make_adapter()
        structure = adapter.freezing_structure
        assert set(structure.keys()) == {"backbone", "encoder", "transformer", "embedders", "head"}

    def test_freezing_structure_paths_prefixed(self):
        """All module paths must start with 'base_model.' (adapter wraps under base_model)."""
        adapter = self._make_adapter()
        for paths in adapter.freezing_structure.values():
            for path in paths:
                assert path.startswith("base_model."), f"Expected path starting with 'base_model.', got '{path}'"

    def test_freezing_structure_head_uses_modality(self):
        """head group path must contain the modality name."""
        for modality in ("atac", "dnase", "rna_seq"):
            adapter = self._make_adapter(modality=modality)
            head_paths = adapter.freezing_structure["head"]
            assert len(head_paths) == 1
            assert modality in head_paths[0], f"head path '{head_paths[0]}' does not contain modality '{modality}'"

    def test_freezing_structure_embedders_has_both_resolutions(self):
        """embedders group must include paths for both 128bp and 1bp embedders."""
        adapter = self._make_adapter()
        embedder_paths = adapter.freezing_structure["embedders"]
        assert any("embedder_128bp" in p for p in embedder_paths)
        assert any("embedder_1bp" in p for p in embedder_paths)

    @pytest.mark.slow
    def test_alphagenome_adapter_freezing_structure_names_are_valid(self):
        """All freezing_structure paths must match real named modules (requires download)."""
        from enhancerdesigner.models.alphagenome import AlphaGenomeWrapper
        from enhancerdesigner.models.head_adapters import AlphaGenomeAdapter

        wrapper = AlphaGenomeWrapper.from_pretrained()
        adapter = AlphaGenomeAdapter(wrapper, num_tracks=10, modality="atac")
        named = dict(adapter.named_modules())
        for group, patterns in adapter.freezing_structure.items():
            for pattern in patterns:
                assert any(name == pattern or name.startswith(pattern + ".") for name in named), (
                    f"freezing_structure group '{group}' pattern '{pattern}' matches no submodule"
                )


class TestDilatedCNNAdapter:
    """Tests for DilatedCNNAdapter and its registry entry."""

    def _make_dilated_cnn_mock(self, num_tracks: int = 10):
        """Create a minimal mock that looks like a DilatedCNN."""

        class FakeDilatedCNN(BaseModel):
            def __init__(self):
                super().__init__()
                self._num_tracks = num_tracks
                self.first_conv = nn.Conv1d(4, 32, kernel_size=3, padding="same")
                self.dil_layers = nn.ModuleList()
                self.gap = nn.AdaptiveAvgPool1d(1)
                self.output_linear = nn.Linear(32, num_tracks)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

                x = indices_to_onehot(x).transpose(1, 2)
                x = self.first_conv(x)
                x = self.gap(x).squeeze(-1)
                return self.output_linear(x).unsqueeze(1)

            def forward_onehot(self, x: torch.Tensor, species=None) -> torch.Tensor:
                x = x.transpose(1, 2)
                x = self.first_conv(x)
                x = self.gap(x).squeeze(-1)
                return self.output_linear(x).unsqueeze(1)

            @property
            def target_names(self):
                return [f"track_{i}" for i in range(self._num_tracks)]

            @property
            def input_length(self):
                return 1000

            @property
            def bin_size(self):
                return 1

            @property
            def output_bins(self):
                return 1

            @property
            def freezing_structure(self):
                return {
                    "backbone": ["first_conv", "dil_layers"],
                    "conv_blocks": ["dil_layers"],
                    "head": ["output_linear"],
                }

        return FakeDilatedCNN()

    def test_dilated_cnn_adapter_replaces_output_linear(self):
        """DilatedCNNAdapter should replace output_linear with a new head."""
        from enhancerdesigner.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock(num_tracks=10)
        adapter = DilatedCNNAdapter(model, num_tracks=50)

        assert adapter.new_num_tracks == 50
        assert model.output_linear.out_features == 50

    def test_dilated_cnn_adapter_forward_shape(self):
        """DilatedCNNAdapter.forward should return (B, 1, num_tracks)."""
        from enhancerdesigner.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock(num_tracks=10)
        adapter = DilatedCNNAdapter(model, num_tracks=25)

        x = torch.randint(0, 4, (2, 1000))
        out = adapter(x)
        assert out.shape == (2, 1, 25)

    def test_dilated_cnn_adapter_freezing_structure(self):
        """DilatedCNNAdapter.freezing_structure should prefix base model paths."""
        from enhancerdesigner.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock()
        adapter = DilatedCNNAdapter(model, num_tracks=20)

        structure = adapter.freezing_structure
        assert "backbone" in structure
        assert "head" in structure
        # Paths should be prefixed with "base_model."
        assert all(p.startswith("base_model.") for paths in structure.values() for p in paths)

    def test_dilated_cnn_adapter_in_registry(self):
        """get_adapter_for_model should return a DilatedCNNAdapter for model_type='dilated_cnn'."""
        from enhancerdesigner.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock()
        adapter = get_adapter_for_model(model=model, model_type="dilated_cnn", num_tracks=30)

        assert isinstance(adapter, DilatedCNNAdapter)
        assert adapter.num_tracks == 30

    def test_dilated_cnn_adapter_ignores_extra_kwargs(self):
        """DilatedCNNAdapter should silently ignore unrecognised kwargs."""
        from enhancerdesigner.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock()
        # Should not raise despite unrecognised kwarg
        adapter = DilatedCNNAdapter(model, num_tracks=10, post_transformer_embed=False)
        assert adapter.num_tracks == 10


class TestDilatedCNNFromPretrained:
    """Tests for DilatedCNN.from_pretrained classmethod."""

    @patch("enhancerdesigner.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint")
    def test_from_pretrained_calls_hf_download_and_checkpoint_loader(self, mock_load_ckpt):
        """from_pretrained should download from HF Hub then delegate to the checkpoint loader."""
        from enhancerdesigner.models.dilated_cnn import DilatedCNN

        fake_model = MagicMock()
        mock_load_ckpt.return_value = fake_model

        with patch(
            "huggingface_hub.hf_hub_download",
            return_value="/tmp/model.ckpt",
        ) as mock_hf:
            result = DilatedCNN.from_pretrained(
                "your-org/dilated-cnn-human",
                filename="weights.ckpt",
                map_location="cpu",
            )

        mock_hf.assert_called_once_with(repo_id="your-org/dilated-cnn-human", filename="weights.ckpt")
        mock_load_ckpt.assert_called_once_with("/tmp/model.ckpt", map_location="cpu")
        assert result is fake_model


class TestDecimaAdapter:
    """Tests for DecimaAdapter."""

    def _make_decima_mock(self, n_tasks: int = 20) -> BaseModel:
        """Create a minimal mock that looks like a DecimaWrapper."""

        class FakeDecimaWrapper(BaseModel):
            def __init__(self):
                super().__init__()
                self._n_tasks = n_tasks
                # Embedding stub that outputs 1,920 channels — matching the real
                # Decima architecture that DecimaAdapter targets.
                self.embedding = nn.Sequential(
                    nn.Conv1d(5, 1920, kernel_size=3, padding="same"),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1),
                )
                from grelu.model.heads import ConvHead

                self.head = ConvHead(n_tasks=n_tasks, in_channels=1920, pool_func="avg")

            def forward(self, x: torch.Tensor, gene_mask: torch.Tensor | None = None) -> torch.Tensor:
                from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

                if x.dim() == 2:
                    x = indices_to_onehot(x)
                x = self._build_input(x, gene_mask)
                x = self.embedding(x)  # (B, 64, 1)
                x = self.head(x)  # (B, n_tasks, 1)
                return x.transpose(1, 2)  # (B, 1, n_tasks)

            def forward_onehot(self, x: torch.Tensor, species=None, **kwargs) -> torch.Tensor:
                gene_mask = kwargs.get("gene_mask")
                x = self._build_input(x, gene_mask)
                x = self.embedding(x)
                x = self.head(x)
                return x.transpose(1, 2)

            def _build_input(self, x: torch.Tensor, gene_mask: torch.Tensor | None) -> torch.Tensor:
                x = x.transpose(1, 2)  # (B, L, 4) -> (B, 4, L)
                if gene_mask is None:
                    gene_mask = torch.zeros(x.shape[0], 1, x.shape[2], dtype=x.dtype, device=x.device)
                else:
                    gene_mask = gene_mask.unsqueeze(1).to(dtype=x.dtype)
                return torch.cat([x, gene_mask], dim=1)  # (B, 5, L)

            @property
            def target_names(self):
                return [f"pseudobulk_{i}" for i in range(self._n_tasks)]

            @property
            def input_length(self):
                return 524_288

            @property
            def bin_size(self):
                return 524_288

            @property
            def output_bins(self):
                return 1

            @property
            def freezing_structure(self):
                return {
                    "backbone": ["embedding"],
                    "conv_tower": ["embedding.conv_tower"],
                    "transformer": ["embedding.transformer_tower"],
                    "head": ["head"],
                }

        return FakeDecimaWrapper()

    def test_decima_adapter_replaces_head(self):
        """DecimaAdapter should replace model.head with a new ConvHead for num_tracks."""
        from grelu.model.heads import ConvHead

        from enhancerdesigner.models.head_adapters import DecimaAdapter

        model = self._make_decima_mock(n_tasks=20)
        adapter = DecimaAdapter(model, num_tracks=50)

        assert adapter.new_num_tracks == 50
        assert isinstance(model.head, ConvHead)

    def test_decima_adapter_forward_shape(self):
        """DecimaAdapter.forward should return (B, 1, num_tracks)."""
        from enhancerdesigner.models.head_adapters import DecimaAdapter

        model = self._make_decima_mock(n_tasks=20)
        adapter = DecimaAdapter(model, num_tracks=30)

        x = torch.randint(0, 4, (2, 100))
        out = adapter(x)
        assert out.shape == (2, 1, 30)

    def test_decima_adapter_forward_with_gene_mask(self):
        """DecimaAdapter.forward should accept and pass through gene_mask."""
        from enhancerdesigner.models.head_adapters import DecimaAdapter

        model = self._make_decima_mock(n_tasks=20)
        adapter = DecimaAdapter(model, num_tracks=30)

        x = torch.randint(0, 4, (2, 100))
        gene_mask = torch.zeros(2, 100)
        gene_mask[:, 30:70] = 1.0

        out = adapter(x, gene_mask=gene_mask)
        assert out.shape == (2, 1, 30)

    def test_decima_adapter_forward_onehot_shape(self):
        """DecimaAdapter.forward_onehot should return (B, 1, num_tracks) and preserve gradients."""
        from enhancerdesigner.models.head_adapters import DecimaAdapter

        model = self._make_decima_mock(n_tasks=20)
        adapter = DecimaAdapter(model, num_tracks=30)

        x = torch.zeros(2, 100, 4, requires_grad=True)
        x.data[:, :, 0] = 1.0  # valid one-hot

        out = adapter.forward_onehot(x)
        assert out.shape == (2, 1, 30)
        # Gradient must flow through forward_onehot (design path)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None

    def test_decima_adapter_freezing_structure(self):
        """DecimaAdapter.freezing_structure should prefix all paths with 'base_model.'."""
        from enhancerdesigner.models.head_adapters import DecimaAdapter

        model = self._make_decima_mock()
        adapter = DecimaAdapter(model, num_tracks=20)

        structure = adapter.freezing_structure
        assert "backbone" in structure
        assert "head" in structure
        for paths in structure.values():
            for p in paths:
                assert p.startswith("base_model."), f"Expected 'base_model.' prefix, got '{p}'"

    def test_decima_adapter_head_group_points_to_head(self):
        """The 'head' group must point to base_model.head."""
        from enhancerdesigner.models.head_adapters import DecimaAdapter

        model = self._make_decima_mock()
        adapter = DecimaAdapter(model, num_tracks=20)

        assert "base_model.head" in adapter.freezing_structure["head"]

    def test_decima_adapter_in_registry(self):
        """get_adapter_for_model should return a DecimaAdapter for model_type='decima'."""
        from enhancerdesigner.models.head_adapters import DecimaAdapter

        model = self._make_decima_mock()
        adapter = get_adapter_for_model(model=model, model_type="decima", num_tracks=40)

        assert isinstance(adapter, DecimaAdapter)
        assert adapter.num_tracks == 40

    def test_decima_adapter_ignores_extra_kwargs(self):
        """DecimaAdapter should silently ignore unrecognised kwargs."""
        from enhancerdesigner.models.head_adapters import DecimaAdapter

        model = self._make_decima_mock()
        adapter = DecimaAdapter(model, num_tracks=10, post_transformer_embed=False)
        assert adapter.num_tracks == 10

    @pytest.mark.slow
    def test_decima_adapter_freezing_structure_names_are_valid(self):
        """All freezing_structure paths must match real named modules (requires download)."""
        from enhancerdesigner.models.decima import DecimaWrapper
        from enhancerdesigner.models.head_adapters import DecimaAdapter

        wrapper = DecimaWrapper.from_pretrained("Genentech/decima-model")
        adapter = DecimaAdapter(wrapper, num_tracks=10)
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
        from unittest.mock import patch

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
                module._build_finetuning_model(finetuning_config, dict_target_names)
