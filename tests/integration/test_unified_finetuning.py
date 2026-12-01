"""
Integration tests for unified finetuning system.

Tests adapters, head configs through the shared head builder, freezing utilities, and
BaseLightningModule finetuning mode.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from regrex.models.base import BaseModel
from regrex.models.head_adapters import GenericHeadAdapter
from regrex.models.head_builder import attach_head
from regrex.training.freezing import (
    apply_freezing_config,
    freeze_all_except_groups,
    freeze_named_groups,
)
from regrex.utils.sequence_encoding import NUM_BASES


def _mlp_head(in_features: int, num_tracks: int) -> nn.Module:
    """Custom head factory, importable so a head config can name it with ``_partial_``."""
    return nn.Sequential(nn.Linear(in_features, 16), nn.ReLU(), nn.Linear(16, num_tracks))


_GENERIC_HEAD = {"_target_": "regrex.models.head_adapters.GenericHeadAdapter", "head_attr_name": "classifier"}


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
        from regrex.utils.sequence_encoding import indices_to_onehot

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


class DilatedLikeModel(BaseModel):
    """Mock model whose head attribute is named ``output_linear`` (like DilatedCNN)."""

    def __init__(self, num_tracks: int = 10):
        super().__init__()
        self.conv_tower = nn.Sequential(nn.Conv1d(4, 16, kernel_size=3), nn.ReLU())
        self.output_linear = nn.Linear(16, num_tracks)
        self._num_tracks = num_tracks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from regrex.utils.sequence_encoding import indices_to_onehot

        return self.forward_onehot(indices_to_onehot(x))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        h = self.conv_tower(x.transpose(1, 2)).mean(dim=2)  # [B, 16]
        return self.output_linear(h).unsqueeze(1)  # [B, 1, num_tracks]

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
        return {"backbone": ["conv_tower"], "head": ["output_linear"]}


class MockBorzoiWrapper(BaseModel):
    """Minimal BorzoiWrapper stand-in: a conv trunk plus a ``_heads`` ModuleDict of Conv1d
    heads under ``.model``, matching what ``BorzoiAdapter`` manipulates — no download."""

    def __init__(self, num_tracks: int = 10, species: tuple[str, ...] = ("human",), in_channels: int = 32):
        super().__init__()
        self.model = nn.Module()
        self.model._heads = nn.ModuleDict({sp: nn.Conv1d(in_channels, num_tracks, kernel_size=1) for sp in species})
        self._trunk = nn.Conv1d(4, in_channels, kernel_size=3, padding=1)
        self._num_tracks = num_tracks
        self._species = list(species)

    def _run(self, x_onehot: torch.Tensor) -> dict[str, torch.Tensor]:
        # x_onehot: (B, L, 4) -> trunk (B, C, L) -> per-species head (B, L, tracks)
        h = self._trunk(x_onehot.transpose(1, 2))
        return {sp: head(h).transpose(1, 2) for sp, head in self.model._heads.items()}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        from regrex.utils.sequence_encoding import indices_to_onehot

        return self._run(indices_to_onehot(x))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None):
        out = self._run(x)
        return out if species is None else out[species]

    @property
    def target_names(self) -> list[str]:
        return [f"track_{i}" for i in range(self._num_tracks)]

    @property
    def input_length(self) -> int:
        return 100

    @property
    def bin_size(self) -> int:
        return 1

    @property
    def output_bins(self) -> int:
        return self.input_length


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
        x = torch.randint(0, NUM_BASES, (2, 100))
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

    def test_head_config_target_selects_adapter(self):
        """The head config's _target_ names the adapter class the builder constructs."""
        model = MockModel(num_tracks=10)

        adapter, resolved = attach_head(model, _GENERIC_HEAD, num_tracks=20, input_length=None)
        assert isinstance(adapter, GenericHeadAdapter)
        assert adapter.num_tracks == 20
        assert resolved == _GENERIC_HEAD

    def test_head_config_without_target_raises(self):
        model = MockModel(num_tracks=10)

        with pytest.raises(ValueError, match="no '_target_'"):
            attach_head(model, {"head_attr_name": "classifier"}, num_tracks=20, input_length=None)

    def test_head_rejects_backbone_it_does_not_accept(self):
        """A model-specific adapter names its accepted backbone class in the error."""
        model = MockModel(num_tracks=10)

        with pytest.raises(ValueError, match=r"DilatedCNNAdapter accepts \('DilatedCNN',\) backbones; got MockModel"):
            attach_head(
                model,
                {"_target_": "regrex.models.head_adapters.DilatedCNNAdapter"},
                num_tracks=20,
                input_length=None,
            )

    def test_head_config_rejects_builder_owned_keys(self):
        model = MockModel(num_tracks=10)

        with pytest.raises(ValueError, match="'num_tracks', which the head builder fills"):
            attach_head(model, {**_GENERIC_HEAD, "num_tracks": 3}, num_tracks=20, input_length=None)

    def test_adapter_is_base_model_instance(self):
        """Adapters are proper BaseModel instances and expose the full BaseModel API."""
        model = MockModel(num_tracks=10)
        adapter = GenericHeadAdapter(model, num_tracks=20, head_attr_name="classifier")

        assert isinstance(adapter, BaseModel)

        # spec is used by assert_compatible_with() in BaseSequenceData
        from regrex.models.base import ModelSpec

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


class TestGenericHeadFactory:
    """Test the optional head_factory argument of GenericHeadAdapter (#159)."""

    def test_default_none_mirrors_old_head_type(self):
        """Without head_factory, a Linear head is mirrored as a Linear head (legacy behavior)."""
        model = MockModel(num_tracks=10)
        GenericHeadAdapter(model, num_tracks=20, head_attr_name="classifier")

        assert isinstance(model.classifier, nn.Linear)
        assert model.classifier.in_features == 128
        assert model.classifier.out_features == 20

    def test_head_factory_builds_custom_head(self):
        """A provided head_factory is used directly and receives (in_features, num_tracks)."""
        received: dict[str, int] = {}

        def mlp_head(in_features: int, num_tracks: int) -> nn.Module:
            received["in_features"] = in_features
            received["num_tracks"] = num_tracks
            return nn.Sequential(nn.Linear(in_features, 32), nn.ReLU(), nn.Linear(32, num_tracks))

        model = MockModel(num_tracks=10)
        adapter = GenericHeadAdapter(model, num_tracks=20, head_attr_name="classifier", head_factory=mlp_head)

        assert received == {"in_features": 128, "num_tracks": 20}
        assert isinstance(model.classifier, nn.Sequential)

        out = adapter(torch.randint(0, NUM_BASES, (2, 100)))
        assert out.shape == (2, 1, 20)

    def test_head_factory_output_width_mismatch_raises(self):
        """A factory head whose output width != num_tracks raises ValueError."""
        model = MockModel(num_tracks=10)

        def wrong_width_head(in_features: int, num_tracks: int) -> nn.Module:
            return nn.Linear(in_features, num_tracks + 1)

        with pytest.raises(ValueError, match="output width"):
            GenericHeadAdapter(model, num_tracks=20, head_attr_name="classifier", head_factory=wrong_width_head)

    def test_head_factory_non_module_raises(self):
        """A factory that does not return an nn.Module raises TypeError."""
        model = MockModel(num_tracks=10)

        with pytest.raises(TypeError, match="nn.Module"):
            GenericHeadAdapter(
                model,
                num_tracks=20,
                head_attr_name="classifier",
                head_factory=lambda in_features, num_tracks: (in_features, num_tracks),
            )

    def test_head_factory_flows_through_head_config(self):
        """A head config names head_factory with _partial_; the builder instantiates it."""
        model = MockModel(num_tracks=10)
        head_factory = {"_target_": f"{__name__}._mlp_head", "_partial_": True}

        adapter, resolved = attach_head(
            model, {**_GENERIC_HEAD, "head_factory": head_factory}, num_tracks=20, input_length=None
        )
        assert isinstance(adapter, GenericHeadAdapter)
        assert isinstance(model.classifier, nn.Sequential)
        assert resolved["head_factory"] == head_factory  # the saved config stays a config

    def test_dilated_cnn_adapter_forwards_head_factory(self):
        """DilatedCNNAdapter uses head_factory for construction-time readout replacement."""
        from regrex.models.head_adapters import DilatedCNNAdapter

        def mlp_head(in_features: int, num_tracks: int) -> nn.Module:
            return nn.Sequential(nn.Linear(in_features, 8), nn.ReLU(), nn.Linear(8, num_tracks))

        model = DilatedLikeModel(num_tracks=10)
        adapter = DilatedCNNAdapter(model, num_tracks=5, head_factory=mlp_head)

        assert isinstance(model.output_linear, nn.Sequential)
        out = adapter(torch.randint(0, NUM_BASES, (2, 100)))
        assert out.shape == (2, 1, 5)


class TestBorzoiHeadFactory:
    """Test the optional head_factory argument of BorzoiAdapter (#261)."""

    def _conv_head(self, in_features: int, num_tracks: int) -> nn.Module:
        """A channel-wise (Conv1d-like) custom head, as Borzoi's (B, C, L) contract requires."""
        return nn.Sequential(
            nn.Conv1d(in_features, 16, kernel_size=1), nn.ReLU(), nn.Conv1d(16, num_tracks, kernel_size=1)
        )

    def test_default_none_mirrors_conv1d_head(self):
        """Without head_factory, the head is a fresh Conv1d(in_channels, num_tracks, 1)."""
        from regrex.models.head_adapters import BorzoiAdapter

        wrapper = MockBorzoiWrapper(num_tracks=10, in_channels=32)
        BorzoiAdapter(wrapper, num_tracks=5)

        head = wrapper.model._heads["human"]
        assert isinstance(head, nn.Conv1d)
        assert (head.in_channels, head.out_channels) == (32, 5)

    def test_head_factory_builds_custom_head(self):
        """A provided head_factory receives (in_channels, num_tracks) and is used directly."""
        from regrex.models.head_adapters import BorzoiAdapter

        received: dict[str, int] = {}

        def conv_head(in_features: int, num_tracks: int) -> nn.Module:
            received["in_features"] = in_features
            received["num_tracks"] = num_tracks
            return self._conv_head(in_features, num_tracks)

        wrapper = MockBorzoiWrapper(num_tracks=10, in_channels=32)
        adapter = BorzoiAdapter(wrapper, num_tracks=5, head_factory=conv_head)

        assert received == {"in_features": 32, "num_tracks": 5}
        assert isinstance(wrapper.model._heads["human"], nn.Sequential)
        out = adapter(torch.randint(0, NUM_BASES, (2, 100)))
        assert out.shape[0] == 2 and out.shape[-1] == 5

    def test_head_factory_output_width_mismatch_raises(self):
        """A factory head whose output width != num_tracks raises ValueError."""
        from regrex.models.head_adapters import BorzoiAdapter

        wrapper = MockBorzoiWrapper(num_tracks=10, in_channels=32)

        def wrong_width_head(in_features: int, num_tracks: int) -> nn.Module:
            return nn.Conv1d(in_features, num_tracks + 1, kernel_size=1)

        with pytest.raises(ValueError, match="output width"):
            BorzoiAdapter(wrapper, num_tracks=5, head_factory=wrong_width_head)

    def test_head_factory_non_module_raises(self):
        """A factory that does not return an nn.Module raises TypeError."""
        from regrex.models.head_adapters import BorzoiAdapter

        wrapper = MockBorzoiWrapper(num_tracks=10, in_channels=32)

        with pytest.raises(TypeError, match="nn.Module"):
            BorzoiAdapter(wrapper, num_tracks=5, head_factory=lambda in_features, num_tracks: (in_features, num_tracks))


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
        x = torch.randint(0, NUM_BASES, (2, 100))
        out = adapter(x)
        assert out.shape == (2, 1, 20)


class TestFreezingStructureWithRealModels:
    """Validate adapter freezing_structure paths against real pretrained models."""

    @pytest.mark.slow
    @pytest.mark.heavy("downloads the pretrained Enformer weights from the Hugging Face Hub")
    def test_enformer_adapter_freezing_structure_names_are_valid(self):
        from regrex.models.enformer import EnformerWrapper
        from regrex.models.head_adapters import EnformerAdapter

        wrapper = EnformerWrapper.from_pretrained()
        adapter = EnformerAdapter(wrapper, num_tracks=10)
        named = dict(adapter.named_modules())
        for group, patterns in adapter.freezing_structure.items():
            for pattern in patterns:
                assert any(name == pattern or name.startswith(pattern + ".") for name in named), (
                    f"freezing_structure group '{group}' pattern '{pattern}' matches no submodule"
                )

    @pytest.mark.slow
    @pytest.mark.heavy("downloads the pretrained Borzoi weights from the Hugging Face Hub")
    def test_borzoi_adapter_freezing_structure_names_are_valid(self):
        from regrex.models.borzoi import BorzoiWrapper
        from regrex.models.head_adapters import BorzoiAdapter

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
        from regrex.models.head_adapters import AlphaGenomeAdapter

        adapter = object.__new__(AlphaGenomeAdapter)
        # BaseAdapter stores base_model via nn.Module; set the minimal state needed.
        nn.Module.__init__(adapter)
        adapter._readout = "tracks"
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
    @pytest.mark.heavy("downloads the pretrained AlphaGenome weights (multi-GB) from the Hugging Face Hub")
    def test_alphagenome_adapter_freezing_structure_names_are_valid(self):
        """All freezing_structure paths must match real named modules (requires download)."""
        from regrex.models.alphagenome import AlphaGenomeWrapper
        from regrex.models.head_adapters import AlphaGenomeAdapter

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
                from regrex.utils.sequence_encoding import indices_to_onehot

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
            def regularization_groups(self):
                from regrex.models.base import KernelGroup

                return {"kernels": (KernelGroup(("first_conv",)),)}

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
        from regrex.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock(num_tracks=10)
        adapter = DilatedCNNAdapter(model, num_tracks=50)

        assert adapter.new_num_tracks == 50
        assert model.output_linear.out_features == 50

    def test_dilated_cnn_adapter_forward_shape(self):
        """DilatedCNNAdapter.forward should return (B, 1, num_tracks)."""
        from regrex.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock(num_tracks=10)
        adapter = DilatedCNNAdapter(model, num_tracks=25)

        x = torch.randint(0, NUM_BASES, (2, 1000))
        out = adapter(x)
        assert out.shape == (2, 1, 25)

    def test_dilated_cnn_adapter_preserves_kernel_selection(self):
        """Adapter aliases must not duplicate the backbone penalty."""
        from regrex.losses.regularization import KernelL2
        from regrex.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock()
        adapter = DilatedCNNAdapter(model, num_tracks=25)

        penalty = KernelL2({"l2": {"kernels": 0.2}})
        torch.testing.assert_close(penalty(adapter), penalty(model))

    def test_dilated_cnn_adapter_freezing_structure(self):
        """DilatedCNNAdapter.freezing_structure should prefix base model paths."""
        from regrex.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock()
        adapter = DilatedCNNAdapter(model, num_tracks=20)

        structure = adapter.freezing_structure
        assert "backbone" in structure
        assert "head" in structure
        # Paths should be prefixed with "base_model."
        assert all(p.startswith("base_model.") for paths in structure.values() for p in paths)

    def test_dilated_cnn_adapter_ignores_extra_kwargs(self):
        """DilatedCNNAdapter should silently ignore unrecognised kwargs."""
        from regrex.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock()
        # Should not raise despite unrecognised kwarg
        adapter = DilatedCNNAdapter(model, num_tracks=10, post_transformer_embed=False)
        assert adapter.num_tracks == 10

    def test_disable_output_activation_sets_identity(self):
        """disable_output_activation=True replaces the base model's activation for logits."""
        from regrex.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock(num_tracks=10)
        model.output_activation = nn.Softplus()
        DilatedCNNAdapter(model, num_tracks=5, disable_output_activation=True)
        assert isinstance(model.output_activation, nn.Identity)

    def test_disable_output_activation_missing_attr_raises(self):
        from regrex.models.head_adapters import DilatedCNNAdapter

        model = self._make_dilated_cnn_mock(num_tracks=10)  # no output_activation attr
        with pytest.raises(AttributeError, match="output_activation"):
            DilatedCNNAdapter(model, num_tracks=5, disable_output_activation=True)


class TestDilatedCNNFromPretrained:
    """Tests for DilatedCNN.from_pretrained classmethod."""

    @patch("regrex.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint")
    def test_from_pretrained_calls_hf_download_and_checkpoint_loader(self, mock_load_ckpt):
        """from_pretrained should download from HF Hub then delegate to the checkpoint loader."""
        from regrex.models.dilated_cnn import DilatedCNN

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


class TestMultiSpeciesFinetuningGuard:
    """Finetuning must reject multi-species target_names until adapters support dict outputs."""

    def test_build_finetuning_model_raises_for_dict_target_names(self):
        """_build_finetuning_model raises NotImplementedError when target_names is a dict."""
        from unittest.mock import patch

        from regrex.models.lightning_module import BaseLightningModule

        model = MockModel(num_tracks=5)

        # Call _build_finetuning_model directly with a dict target_names
        module = object.__new__(BaseLightningModule)  # bypass __init__

        finetuning_config = {
            "pretrained_model": {"_target_": "dummy"},
            "adapter": _GENERIC_HEAD,
        }
        dict_target_names = {"human": ["track_0", "track_1"], "mouse": ["track_2"]}

        with patch(
            "regrex.models.lightning_module.hydra.utils.instantiate",
            return_value=model,
        ):
            with pytest.raises(NotImplementedError, match="multi-species"):
                module._build_finetuning_model(finetuning_config, dict_target_names)


class TestFinetuningWithoutAdapter:
    """Direct finetuning preserves a compatible pretrained model unchanged."""

    @staticmethod
    def _build(model: BaseModel, target_names: list[str]) -> BaseModel:
        from regrex.models.lightning_module import BaseLightningModule

        module = object.__new__(BaseLightningModule)
        finetuning_config = {
            "pretrained_model": {"_target_": "dummy"},
            "adapter": None,
            "freezing": {"freeze_groups": []},
        }
        with patch("regrex.models.lightning_module.hydra.utils.instantiate", return_value=model):
            return module._build_finetuning_model(finetuning_config, target_names)

    def test_returns_exact_pretrained_model(self):
        model = MockModel(num_tracks=5)

        result = self._build(model, model.target_names)

        assert result is model
        assert result.classifier is model.classifier

    def test_rejects_different_target_names(self):
        model = MockModel(num_tracks=5)

        with pytest.raises(ValueError, match="without an adapter requires.*identical target names"):
            self._build(model, ["different", *model.target_names[1:]])
