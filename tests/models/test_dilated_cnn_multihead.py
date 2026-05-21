"""Tests for DilatedCNN multi-species (multi-head) support."""

import pytest
import torch

from enhancerdesigner.models.dilated_cnn import DilatedCNN, create_dilated_cnn


def _shared_kwargs(**overrides) -> dict:
    """Minimal kwargs for fast multi-head tests."""
    defaults = {
        "seq_len": 256,
        "output_length": 1,
        "first_conv_filters": 16,
        "first_conv_filter_size": 5,
        "first_conv_pool": None,
        "first_conv_activation": {"_target_": "torch.nn.GELU"},
        "first_conv_normalization": None,
        "first_conv_dropout": None,
        "n_dil_layers": 2,
        "num_filters": 16,
        "filter_size": 3,
        "activation": {"_target_": "torch.nn.ReLU"},
        "normalization": None,
        "dropout": None,
        "output_activation": {"_target_": "torch.nn.Softplus"},
        "dense_bias": True,
    }
    defaults.update(overrides)
    return defaults


@pytest.fixture()
def single_head_model() -> DilatedCNN:
    """Single-species model via output_heads."""
    return DilatedCNN(
        **_shared_kwargs(
            num_classes=5,
            target_names=[f"track_{i}" for i in range(5)],
            output_heads={"head": 5},
        )
    )


@pytest.fixture()
def multi_head_model() -> DilatedCNN:
    """Multi-species model with two heads."""
    target_names = {
        "Homo_sapiens": [f"human_track_{i}" for i in range(5)],
        "Mus_musculus": [f"mouse_track_{i}" for i in range(3)],
    }
    return DilatedCNN(
        **_shared_kwargs(
            num_classes=8,
            target_names=target_names,
            output_heads={"Homo_sapiens": 5, "Mus_musculus": 3},
        )
    )


class TestSingleHeadRegression:
    """Regression tests: single-species forward returns (B, 1, C) tensor."""

    def test_forward_returns_tensor(self, single_head_model: DilatedCNN) -> None:
        x = torch.randint(0, 4, (2, 256))
        out = single_head_model(x)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 1, 5)

    def test_forward_onehot_returns_tensor(self, single_head_model: DilatedCNN) -> None:
        x = torch.randn(2, 256, 4)
        out = single_head_model.forward_onehot(x)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 1, 5)

    def test_is_single_head_true(self, single_head_model: DilatedCNN) -> None:
        assert single_head_model.is_single_head is True


class TestMultiHeadForward:
    """Multi-species forward returns dict with correct shapes per species."""

    def test_forward_returns_dict(self, multi_head_model: DilatedCNN) -> None:
        x = torch.randint(0, 4, (2, 256))
        out = multi_head_model(x)
        assert isinstance(out, dict)
        assert set(out.keys()) == {"Homo_sapiens", "Mus_musculus"}

    def test_forward_shapes_per_species(self, multi_head_model: DilatedCNN) -> None:
        x = torch.randint(0, 4, (2, 256))
        out = multi_head_model(x)
        assert out["Homo_sapiens"].shape == (2, 1, 5)
        assert out["Mus_musculus"].shape == (2, 1, 3)

    def test_is_single_head_false(self, multi_head_model: DilatedCNN) -> None:
        assert multi_head_model.is_single_head is False


class TestMultiHeadForwardOnehot:
    """Multi-species forward_onehot with and without species argument."""

    def test_without_species_returns_dict(self, multi_head_model: DilatedCNN) -> None:
        x = torch.randn(2, 256, 4)
        out = multi_head_model.forward_onehot(x)
        assert isinstance(out, dict)
        assert set(out.keys()) == {"Homo_sapiens", "Mus_musculus"}
        assert out["Homo_sapiens"].shape == (2, 1, 5)
        assert out["Mus_musculus"].shape == (2, 1, 3)

    def test_with_species_returns_tensor(self, multi_head_model: DilatedCNN) -> None:
        x = torch.randn(2, 256, 4)
        out = multi_head_model.forward_onehot(x, species="Homo_sapiens")
        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 1, 5)

    def test_with_species_mouse(self, multi_head_model: DilatedCNN) -> None:
        x = torch.randn(2, 256, 4)
        out = multi_head_model.forward_onehot(x, species="Mus_musculus")
        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 1, 3)

    def test_invalid_species_raises(self, multi_head_model: DilatedCNN) -> None:
        x = torch.randn(2, 256, 4)
        with pytest.raises(ValueError, match="Species 'Rattus' not in model outputs"):
            multi_head_model.forward_onehot(x, species="Rattus")


class TestBackboneSharing:
    """Backbone parameters are shared (same object across species)."""

    def test_backbone_shared_across_heads(self, multi_head_model: DilatedCNN) -> None:
        # All heads share first_conv and dil_layers — verify there's only one copy
        first_conv_params = list(multi_head_model.first_conv.parameters())
        assert len(first_conv_params) == 1  # single weight tensor (no bias)

        # dil_layers is a single ModuleList, not duplicated
        assert len(multi_head_model.dil_layers) == 2

    def test_heads_are_independent(self, multi_head_model: DilatedCNN) -> None:
        human_head = multi_head_model._heads["Homo_sapiens"]
        mouse_head = multi_head_model._heads["Mus_musculus"]

        # Different output sizes
        assert human_head.out_features == 5
        assert mouse_head.out_features == 3

        # Different parameter objects
        assert human_head.weight is not mouse_head.weight


class TestGradientFlow:
    """Gradient flows through both forward and forward_onehot paths."""

    def test_gradient_forward(self, multi_head_model: DilatedCNN) -> None:
        x = torch.randint(0, 4, (2, 256))
        out = multi_head_model(x)
        loss = out["Homo_sapiens"].sum() + out["Mus_musculus"].sum()
        loss.backward()

        # Backbone gets gradients
        assert multi_head_model.first_conv.weight.grad is not None
        # Both heads get gradients
        assert multi_head_model._heads["Homo_sapiens"].weight.grad is not None
        assert multi_head_model._heads["Mus_musculus"].weight.grad is not None

    def test_gradient_forward_onehot(self, multi_head_model: DilatedCNN) -> None:
        x = torch.randn(2, 256, 4, requires_grad=True)
        out = multi_head_model.forward_onehot(x, species="Homo_sapiens")
        loss = out.sum()
        loss.backward()

        # Gradient flows back to input
        assert x.grad is not None
        assert x.grad.abs().sum() > 0

    def test_gradient_forward_onehot_single_head(self, single_head_model: DilatedCNN) -> None:
        x = torch.randn(2, 256, 4, requires_grad=True)
        out = single_head_model.forward_onehot(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None
        assert x.grad.abs().sum() > 0


class TestFactory:
    """Factory handles both list and dict target_names."""

    def test_factory_list_target_names(self) -> None:
        target_names = [f"track_{i}" for i in range(5)]
        model = create_dilated_cnn(target_names=target_names, **_shared_kwargs())
        assert model.is_single_head is True
        assert isinstance(model.target_names, list)
        assert len(model.target_names) == 5

        x = torch.randint(0, 4, (2, 256))
        out = model(x)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 1, 5)

    def test_factory_dict_target_names(self) -> None:
        target_names = {
            "Homo_sapiens": [f"human_track_{i}" for i in range(5)],
            "Mus_musculus": [f"mouse_track_{i}" for i in range(3)],
        }
        model = create_dilated_cnn(target_names=target_names, **_shared_kwargs())
        assert model.is_single_head is False
        assert isinstance(model.target_names, dict)

        x = torch.randint(0, 4, (2, 256))
        out = model(x)
        assert isinstance(out, dict)
        assert out["Homo_sapiens"].shape == (2, 1, 5)
        assert out["Mus_musculus"].shape == (2, 1, 3)


class TestBackwardCompatibility:
    """Old checkpoints with output_linear keys load correctly."""

    def test_load_state_dict_migrates_output_linear(self) -> None:
        model = DilatedCNN(
            **_shared_kwargs(
                num_classes=5,
                target_names=[f"track_{i}" for i in range(5)],
            )
        )
        # Simulate old state dict with output_linear instead of _heads.head
        state_dict = model.state_dict()
        old_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace("_heads.head.", "output_linear.", 1)
            old_state_dict[new_key] = value

        # Create a fresh model and load old state dict
        model2 = DilatedCNN(
            **_shared_kwargs(
                num_classes=5,
                target_names=[f"track_{i}" for i in range(5)],
            )
        )
        model2.load_state_dict(old_state_dict)

        # Verify weights match
        torch.testing.assert_close(
            model2._heads["head"].weight,
            model._heads["head"].weight,
        )

    def test_target_names_property_multi_species(self, multi_head_model: DilatedCNN) -> None:
        assert isinstance(multi_head_model.target_names, dict)
        assert "Homo_sapiens" in multi_head_model.target_names
        assert "Mus_musculus" in multi_head_model.target_names
