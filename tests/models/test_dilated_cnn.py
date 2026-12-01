"""
Tests for DilatedCNN model properties and functionality.

Test coverage includes:
- Model initialization and configuration (kwargs-based)
- Forward pass with different input shapes
- Output shape validation
- Activation functions (Hydra _target_)
- Batch normalization and dropout
- Pooling layers
- Error handling
- BaseModel interface compliance
"""

from pathlib import Path

import hydra
import pytest
import torch
from hydra import compose, initialize_config_dir

from regrex.models.base import BaseModel
from regrex.models.dilated_cnn import DilatedCNN, create_dilated_cnn, load_dilated_cnn_from_lightning_checkpoint
from regrex.models.lightning_module import BaseLightningModule
from regrex.models.model_zoo import load_model
from regrex.models.pooling import masked_mean
from regrex.utils.sequence_encoding import N_INDEX, NUM_BASES, indices_to_onehot

# ---------------------------------------------------------------------------
# Helpers – common kwargs dicts
# ---------------------------------------------------------------------------


def _basic_kwargs(**overrides) -> dict:
    """Basic DilatedCNN kwargs for testing."""
    defaults = {
        "input_length": 1024,
        "num_classes": 10,
        "target_names": [f"track_{i}" for i in range(10)],
        "output_bins": 1,
        "first_conv_filters": 64,
        "first_conv_filter_size": 5,
        "first_conv_pool": {"_target_": "torch.nn.MaxPool1d", "kernel_size": 2, "padding": 1},
        "first_conv_activation": {"_target_": "torch.nn.GELU"},
        "first_conv_normalization": None,
        "first_conv_dropout": {"_target_": "torch.nn.Dropout", "p": 0.1},
        "n_dil_layers": 4,
        "num_filters": 64,
        "filter_size": 3,
        "activation": {"_target_": "torch.nn.ReLU"},
        "normalization": None,
        "dropout": {"_target_": "torch.nn.Dropout", "p": 0.1},
        "output_activation": {"_target_": "torch.nn.Softplus"},
        "dense_bias": True,
    }
    defaults.update(overrides)
    return defaults


def _minimal_kwargs(**overrides) -> dict:
    """Minimal kwargs for fast tests."""
    defaults = {
        "input_length": 256,
        "num_classes": 2,
        "target_names": ["track_0", "track_1"],
        "output_bins": 1,
        "first_conv_filters": 16,
        "first_conv_filter_size": 5,
        "first_conv_pool": None,
        "first_conv_activation": {"_target_": "torch.nn.GELU"},
        "first_conv_normalization": None,
        "first_conv_dropout": {"_target_": "torch.nn.Dropout", "p": 0.1},
        "n_dil_layers": 2,
        "num_filters": 16,
        "filter_size": 3,
        "activation": {"_target_": "torch.nn.ReLU"},
        "normalization": None,
        "dropout": {"_target_": "torch.nn.Dropout", "p": 0.1},
        "output_activation": {"_target_": "torch.nn.Softplus"},
        "dense_bias": True,
    }
    defaults.update(overrides)
    return defaults


@pytest.fixture
def basic_kwargs():
    return _basic_kwargs()


@pytest.fixture
def minimal_kwargs():
    return _minimal_kwargs()


class TestInitialization:
    """Test DilatedCNN initialization."""

    def test_basic_init(self, basic_kwargs):
        model = DilatedCNN(**basic_kwargs)
        assert model is not None
        assert model.target_names == basic_kwargs["target_names"]
        assert model.num_input_channels == NUM_BASES

    def test_minimal_init(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        assert model is not None
        assert len(model.dil_layers) == minimal_kwargs["n_dil_layers"]

    def test_custom_parameters(self):
        kwargs = _basic_kwargs(
            input_length=512,
            num_classes=5,
            target_names=["a", "b", "c", "d", "e"],
            first_conv_filters=128,
            first_conv_filter_size=7,
            first_conv_pool={"_target_": "torch.nn.MaxPool1d", "kernel_size": 4, "padding": 2},
            first_conv_activation={"_target_": "torch.nn.ReLU"},
            first_conv_dropout={"_target_": "torch.nn.Dropout", "p": 0.2},
            n_dil_layers=6,
            num_filters=128,
            filter_size=5,
            activation={"_target_": "torch.nn.GELU"},
            output_activation={"_target_": "torch.nn.Sigmoid"},
            dropout={"_target_": "torch.nn.Dropout", "p": 0.3},
            normalization=None,
            dense_bias=False,
        )
        model = DilatedCNN(**kwargs)
        assert len(model.dil_layers) == 6

    def test_layer_count(self, basic_kwargs):
        model = DilatedCNN(**basic_kwargs)
        assert len(model.dil_layers) == basic_kwargs["n_dil_layers"]

    def test_no_pooling_layer(self):
        kwargs = _minimal_kwargs(first_conv_pool=None)
        model = DilatedCNN(**kwargs)
        assert model.first_pool is None


class TestBaseModelInterface:
    """Test that DilatedCNN implements the BaseModel interface."""

    def test_is_base_model(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        assert isinstance(model, BaseModel)

    def test_input_length_property(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        assert model.input_length == minimal_kwargs["input_length"]

    def test_bin_size_property(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        assert model.bin_size == 1

    def test_output_bins_property(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        assert model.output_bins == 1

    def test_num_tracks_property(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        assert model.num_tracks == len(minimal_kwargs["target_names"])

    def test_target_names_settable(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        model.target_names = ["new_a", "new_b"]
        assert model.target_names == ["new_a", "new_b"]

    def test_freezing_structure_names_are_valid(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        named = dict(model.named_modules())
        for group, patterns in model.freezing_structure.items():
            for pattern in patterns:
                assert any(name == pattern or name.startswith(pattern + ".") for name in named), (
                    f"freezing_structure group '{group}' pattern '{pattern}' matches no submodule"
                )


class TestActivationFunctions:
    """Test activation function selection via Hydra _target_."""

    @pytest.mark.parametrize(
        "target",
        [
            {"_target_": "torch.nn.ReLU"},
            {"_target_": "torch.nn.GELU"},
            {"_target_": "torch.nn.Softplus"},
            {"_target_": "torch.nn.Sigmoid"},
            {"_target_": "torch.nn.Tanh"},
            {"_target_": "torch.nn.Identity"},
        ],
    )
    def test_valid_activations(self, target):
        kwargs = _minimal_kwargs(
            activation=target,
            first_conv_activation=target,
            output_activation=target,
        )
        model = DilatedCNN(**kwargs)
        assert model.first_activation is not None
        assert model.output_activation is not None


class TestForwardPass:
    """Test forward pass functionality."""

    def test_basic_forward_pass(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        batch_size = 4
        x = torch.randint(0, NUM_BASES, (batch_size, minimal_kwargs["input_length"]))
        with torch.no_grad():
            output = model(x)
        # Output shape is (B, 1, num_classes) after GAP
        assert output.shape == (batch_size, 1, minimal_kwargs["num_classes"])

    def test_single_sample_forward(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        x = torch.randint(0, NUM_BASES, (1, minimal_kwargs["input_length"]))
        with torch.no_grad():
            output = model(x)
        assert output.shape == (1, 1, minimal_kwargs["num_classes"])

    def test_batch_forward(self, basic_kwargs):
        model = DilatedCNN(**basic_kwargs)
        model.eval()
        batch_size = 16
        x = torch.randint(0, NUM_BASES, (batch_size, basic_kwargs["input_length"]))
        with torch.no_grad():
            output = model(x)
        assert output.shape == (batch_size, 1, basic_kwargs["num_classes"])

    def test_output_activation_applied(self, minimal_kwargs):
        kwargs = {**minimal_kwargs, "output_activation": {"_target_": "torch.nn.Softplus"}}
        model = DilatedCNN(**kwargs)
        model.eval()
        x = torch.randint(0, NUM_BASES, (2, kwargs["input_length"]))
        with torch.no_grad():
            output = model(x)
        assert (output >= 0).all()

    def test_different_batch_sizes(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        for batch_size in [1, 2, 8, 16]:
            x = torch.randint(0, NUM_BASES, (batch_size, minimal_kwargs["input_length"]))
            with torch.no_grad():
                output = model(x)
            assert output.shape[0] == batch_size

    def test_gradient_flow(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        model.train()
        x = torch.randint(0, NUM_BASES, (2, minimal_kwargs["input_length"]))
        output = model(x)
        loss = output.sum()
        loss.backward()
        assert model.first_conv.weight.grad is not None
        assert model.first_conv.weight.grad.abs().sum() > 0


class TestInputValidation:
    """Test input validation and error handling."""

    def test_wrong_sequence_length(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        x = torch.randint(0, NUM_BASES, (2, minimal_kwargs["input_length"] + 100))
        with pytest.raises(AssertionError):
            model(x)

    def test_wrong_input_dimensions(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        x = torch.randint(0, NUM_BASES, (minimal_kwargs["input_length"],))
        with pytest.raises(AssertionError):
            model(x)

    def test_multi_bin_output_rejected(self, minimal_kwargs):
        with pytest.raises(ValueError, match="output_bins == 1"):
            DilatedCNN(**{**minimal_kwargs, "output_bins": 2})

    def test_correct_input_format(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        x = torch.randint(0, NUM_BASES, (4, minimal_kwargs["input_length"]))
        with torch.no_grad():
            output = model(x)
        assert output is not None


class TestBatchNormalization:
    """Test batch normalization functionality."""

    def test_batch_norm_enabled(self):
        kwargs = _minimal_kwargs(
            n_dil_layers=3,
            normalization={"_target_": "torch.nn.BatchNorm1d", "momentum": 0.1, "eps": 1e-3},
        )
        model = DilatedCNN(**kwargs)
        assert hasattr(model, "first_bn")
        for layer_dict in model.dil_layers:
            assert "bn" in layer_dict

    def test_batch_norm_disabled(self):
        kwargs = _minimal_kwargs(n_dil_layers=3, normalization=None)
        model = DilatedCNN(**kwargs)
        for layer_dict in model.dil_layers:
            assert "bn" not in layer_dict


class TestDropout:
    """Test dropout functionality."""

    def test_dropout_layers_exist(self, basic_kwargs):
        model = DilatedCNN(**basic_kwargs)
        assert model.first_dropout is not None
        for layer_dict in model.dil_layers:
            assert "dropout" in layer_dict

    def test_no_dropout(self):
        kwargs = _minimal_kwargs(
            n_dil_layers=3,
            first_conv_dropout=None,
            dropout=None,
        )
        model = DilatedCNN(**kwargs)
        for layer_dict in model.dil_layers:
            assert "dropout" not in layer_dict

    def test_dropout_behavior_train_vs_eval(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        x = torch.randint(0, NUM_BASES, (4, minimal_kwargs["input_length"]))
        model.eval()
        with torch.no_grad():
            out_a = model(x)
            out_b = model(x)
        assert torch.allclose(out_a, out_b)


class TestPoolingLayers:
    """Test pooling layer functionality."""

    def test_max_pooling_present(self):
        kwargs = _minimal_kwargs(
            first_conv_pool={"_target_": "torch.nn.MaxPool1d", "kernel_size": 4, "padding": 2},
        )
        model = DilatedCNN(**kwargs)
        assert model.first_pool is not None

    def test_no_pooling(self):
        kwargs = _minimal_kwargs(first_conv_pool=None)
        model = DilatedCNN(**kwargs)
        assert model.first_pool is None

    def test_output_shape_with_pooling(self):
        kwargs = _basic_kwargs()
        model = DilatedCNN(**kwargs)
        model.eval()
        x = torch.randint(0, NUM_BASES, (2, kwargs["input_length"]))
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 1, kwargs["num_classes"])


class TestResidualConnections:
    """Test residual connections in dilated layers."""

    def test_residual_connection_dimensions(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        x = torch.randint(0, NUM_BASES, (2, minimal_kwargs["input_length"]))
        with torch.no_grad():
            output = model(x)
        assert output is not None

    def test_residual_gradient_flow(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        model.train()
        x = torch.randint(0, NUM_BASES, (2, minimal_kwargs["input_length"]))
        output = model(x)
        loss = output.sum()
        loss.backward()
        for layer_dict in model.dil_layers:
            assert layer_dict["conv"].weight.grad is not None


class TestDilationRates:
    """Test dilation rates in convolutional layers."""

    def test_exponential_dilation(self, basic_kwargs):
        model = DilatedCNN(**basic_kwargs)
        expected_dilations = [2**i for i in range(1, basic_kwargs["n_dil_layers"] + 1)]
        for i, layer_dict in enumerate(model.dil_layers):
            actual = layer_dict["conv"].dilation[0]
            assert actual == expected_dilations[i], f"Layer {i}: expected {expected_dilations[i]}, got {actual}"


class TestOutputShape:
    """Test output shape with various configurations."""

    def test_output_shape_matches_config(self, basic_kwargs):
        model = DilatedCNN(**basic_kwargs)
        model.eval()
        batch_size = 8
        x = torch.randint(0, NUM_BASES, (batch_size, basic_kwargs["input_length"]))
        with torch.no_grad():
            output = model(x)
        assert output.shape == (batch_size, 1, basic_kwargs["num_classes"])

    @pytest.mark.parametrize("num_classes", [1, 5, 10, 50])
    def test_different_num_classes(self, num_classes):
        kwargs = _basic_kwargs(
            input_length=1024,
            num_classes=num_classes,
            target_names=[f"t{i}" for i in range(num_classes)],
            n_dil_layers=4,
        )
        model = DilatedCNN(**kwargs)
        model.eval()
        x = torch.randint(0, NUM_BASES, (4, kwargs["input_length"]))
        with torch.no_grad():
            output = model(x)
        assert output.shape[2] == num_classes


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_dilated_layer(self):
        kwargs = _minimal_kwargs(n_dil_layers=1)
        model = DilatedCNN(**kwargs)
        model.eval()
        x = torch.randint(0, NUM_BASES, (2, kwargs["input_length"]))
        with torch.no_grad():
            output = model(x)
        assert output.shape == (2, 1, 2)

    def test_many_dilated_layers(self):
        kwargs = _minimal_kwargs(input_length=2048, num_classes=3, target_names=["t1", "t2", "t3"], n_dil_layers=10)
        model = DilatedCNN(**kwargs)
        assert len(model.dil_layers) == 10

    def test_minimal_sequence_length(self):
        kwargs = _minimal_kwargs(input_length=128, n_dil_layers=2)
        model = DilatedCNN(**kwargs)
        model.eval()
        x = torch.randint(0, NUM_BASES, (2, 128))
        with torch.no_grad():
            output = model(x)
        assert output is not None


class TestWeightInit:
    """Test the optional weight_init scheme."""

    def test_default_is_none(self, minimal_kwargs):
        # Should construct without applying any custom init (PyTorch defaults).
        model = DilatedCNN(**minimal_kwargs)
        assert model is not None

    def test_he_normal_zeroes_biases(self):
        kwargs = _minimal_kwargs(dense_bias=True, weight_init="he_normal")
        model = DilatedCNN(**kwargs)
        torch.testing.assert_close(model.output_linear.bias, torch.zeros_like(model.output_linear.bias))

    def test_he_normal_changes_conv_weights(self):
        torch.manual_seed(0)
        default = DilatedCNN(**_minimal_kwargs())
        torch.manual_seed(0)
        he = DilatedCNN(**_minimal_kwargs(weight_init="he_normal"))
        assert not torch.equal(default.first_conv.weight, he.first_conv.weight)

    def test_unsupported_scheme_raises(self):
        with pytest.raises(ValueError, match="Unsupported weight_init"):
            DilatedCNN(**_minimal_kwargs(weight_init="glorot"))


class TestKernelL2:
    """Test explicit CRESted-style convolution-kernel regularization."""

    def test_matches_sum_of_convolution_kernel_squares(self):
        from regrex.losses.regularization import KernelL2

        model = DilatedCNN(**_minimal_kwargs())
        expected = model.first_conv.weight.square().sum()
        expected = expected + sum(layer["conv"].weight.square().sum() for layer in model.dil_layers)
        torch.testing.assert_close(KernelL2({"l2": {"kernels": 1e-5}})(model), 1e-5 * expected)

    def test_excludes_dense_head(self):
        from regrex.losses.regularization import KernelL2

        model = DilatedCNN(**_minimal_kwargs())
        model.first_conv.weight.data.zero_()
        for layer in model.dil_layers:
            layer["conv"].weight.data.zero_()
        model.output_linear.weight.data.fill_(100.0)
        torch.testing.assert_close(KernelL2({"l2": {"kernels": 1e-5}})(model), torch.tensor(0.0))

    def test_zero_coefficient_disables_regularization(self):
        from regrex.losses.regularization import KernelL2

        model = DilatedCNN(**_minimal_kwargs())
        torch.testing.assert_close(KernelL2()(model), torch.tensor(0.0))


class TestCrestedPreset:
    """The conf/model/crested.yaml preset reproduces CRESted's dilated_cnn via DilatedCNN."""

    def _instantiate(self, num_tracks: int = 5) -> DilatedCNN:
        cfg_dir = str((Path(__file__).parents[2] / "conf").resolve())
        with initialize_config_dir(version_base=None, config_dir=cfg_dir):
            cfg = compose(config_name=None, overrides=["+model=crested"]).model
        return hydra.utils.instantiate(
            cfg, target_names=[f"t{i}" for i in range(num_tracks)], _convert_="all", _recursive_=False
        )

    def test_reproduces_crested_architecture(self):
        model = self._instantiate()
        assert isinstance(model, DilatedCNN)
        assert model.first_conv.weight.shape[-1] == 5  # CRESted first-conv kernel
        assert len(model.dil_layers) == 8
        assert "bn" in model.dil_layers[0]  # BatchNorm in the dilated tower
        # he_normal init zeroes the dense bias.
        torch.testing.assert_close(model.output_linear.bias, torch.zeros_like(model.output_linear.bias))

    def test_forward_shape(self):
        model = self._instantiate(num_tracks=3).eval()
        x = torch.randint(0, NUM_BASES, (2, model.input_length))
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 1, 3)


class TestModelProperties:
    """Test model properties and attributes."""

    def test_target_names_preserved(self, basic_kwargs):
        model = DilatedCNN(**basic_kwargs)
        assert model.target_names == basic_kwargs["target_names"]

    def test_num_input_channels(self, basic_kwargs):
        model = DilatedCNN(**basic_kwargs)
        assert model.num_input_channels == NUM_BASES


class TestIntegrationScenarios:
    """Test realistic integration scenarios."""

    @pytest.mark.slow
    def test_typical_training_scenario(self):
        kwargs = _basic_kwargs(
            input_length=1024,
            num_classes=20,
            target_names=[f"celltype_{i}" for i in range(20)],
            first_conv_filters=256,
            n_dil_layers=6,
            num_filters=256,
            first_conv_pool=None,
        )
        model = DilatedCNN(**kwargs)
        model.train()
        batch_size = 8
        x = torch.randint(0, NUM_BASES, (batch_size, kwargs["input_length"]))
        output = model(x)
        target = torch.randn(batch_size, 1, kwargs["num_classes"])
        loss = torch.nn.functional.mse_loss(output, target)
        loss.backward()
        assert output.shape == target.shape
        assert loss.item() >= 0

    def test_inference_scenario(self, basic_kwargs):
        model = DilatedCNN(**basic_kwargs)
        model.eval()
        batch_size = 16
        x = torch.randint(0, NUM_BASES, (batch_size, basic_kwargs["input_length"]))
        with torch.no_grad():
            output = model(x)
        assert output.shape == (batch_size, 1, basic_kwargs["num_classes"])
        assert not output.requires_grad


class TestCheckpointRoundTrip:
    """Test save/load checkpoint round-trip."""

    def test_state_dict_roundtrip(self, minimal_kwargs, tmp_path):
        model_a = DilatedCNN(**minimal_kwargs)
        model_a.eval()
        x = torch.randint(0, NUM_BASES, (2, minimal_kwargs["input_length"]))
        with torch.no_grad():
            out_a = model_a(x)

        path = tmp_path / "model.pt"
        torch.save(model_a.state_dict(), path)

        model_b = DilatedCNN(**minimal_kwargs)
        model_b.load_state_dict(torch.load(path, weights_only=True))
        model_b.eval()
        with torch.no_grad():
            out_b = model_b(x)

        assert torch.allclose(out_a, out_b)

    def test_lightning_checkpoint_roundtrip_through_load_model(self, minimal_kwargs, tmp_path):
        """A checkpoint saved with the current geometry keys reloads with identical config, state and outputs."""
        torch.manual_seed(0)
        model_config = {"_target_": "regrex.models.dilated_cnn.create_dilated_cnn", **minimal_kwargs}
        del model_config["num_classes"], model_config["target_names"]
        module = BaseLightningModule(
            mode="single-species",
            species="human",
            target_names=minimal_kwargs["target_names"],
            model_config=model_config,
            optimizer_config={"_target_": "torch.optim.Adam", "_partial_": True},
            scheduler_config={},
            loss_fn_config={"_target_": "torch.nn.MSELoss"},
            learning_rate=1e-3,
            train_metrics_config=[],
            val_metrics_config=[],
        )
        original = module.model.eval()
        path = tmp_path / "tiny.ckpt"
        torch.save({"hyper_parameters": dict(module.hparams), "state_dict": module.state_dict()}, path)

        saved_config = torch.load(path, weights_only=False)["hyper_parameters"]["model_config"]
        assert saved_config == model_config

        x = torch.randint(0, NUM_BASES, (2, minimal_kwargs["input_length"]), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            expected = original(x)
        for loaded in (load_model(str(path)), load_dilated_cnn_from_lightning_checkpoint(path)):
            assert type(loaded) is DilatedCNN
            assert loaded.input_length == minimal_kwargs["input_length"]
            assert loaded.output_bins == 1
            assert loaded.target_names == minimal_kwargs["target_names"]
            torch.testing.assert_close(loaded.state_dict(), original.state_dict())
            with torch.no_grad():
                torch.testing.assert_close(loaded(x), expected)

            onehot = indices_to_onehot(x).requires_grad_(True)
            loaded.forward_onehot(onehot).sum().backward()
            assert onehot.grad is not None
            assert onehot.grad.abs().sum() > 0


class TestCreateDilatedCnn:
    """Test create_dilated_cnn factory function."""

    def test_dict_target_names_raises(self):
        """Multi-species dict target_names must raise NotImplementedError."""
        with pytest.raises(NotImplementedError, match="does not support multi-species"):
            create_dilated_cnn(
                target_names={"human": ["h1", "h2"], "mouse": ["m1"]},
                input_length=100,
                output_bins=1,
                first_conv_filters=16,
                first_conv_filter_size=5,
                first_conv_pool=None,
                first_conv_activation={"_target_": "torch.nn.ReLU"},
                first_conv_normalization=None,
                first_conv_dropout=None,
                n_dil_layers=2,
                num_filters=16,
                filter_size=3,
                activation={"_target_": "torch.nn.ReLU"},
                normalization=None,
                dropout=None,
                output_activation=None,
                dense_bias=True,
            )

    def test_list_target_names_works(self):
        """Single-species list target_names should succeed."""
        model = create_dilated_cnn(
            target_names=["a", "b"],
            input_length=100,
            output_bins=1,
            first_conv_filters=16,
            first_conv_filter_size=5,
            first_conv_pool=None,
            first_conv_activation={"_target_": "torch.nn.ReLU"},
            first_conv_normalization=None,
            first_conv_dropout=None,
            n_dil_layers=2,
            num_filters=16,
            filter_size=3,
            activation={"_target_": "torch.nn.ReLU"},
            normalization=None,
            dropout=None,
            output_activation=None,
            dense_bias=True,
        )
        assert isinstance(model, DilatedCNN)
        assert model.target_names == ["a", "b"]


class TestPredictOnDesign:
    """Test inherited BaseModel.predict_on_design for DilatedCNN."""

    def test_output_shape_with_reduce(self, minimal_kwargs):
        """Short design -> (B, num_tracks) with reduce='mean'."""
        model = DilatedCNN(**minimal_kwargs)
        model.eval()

        # Design shorter than input_length (256), e.g. 128
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (2, 128)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )  # (2, NUM_BASES, 128)

        with torch.no_grad():
            y = model.predict_on_design(x, reduce="mean")

        assert y.shape == (2, minimal_kwargs["num_classes"])

    def test_output_shape_no_reduce(self, minimal_kwargs):
        """Short design -> (B, 1, num_tracks) without reduce (output_bins=1)."""
        model = DilatedCNN(**minimal_kwargs)
        model.eval()

        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 128)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        with torch.no_grad():
            y = model.predict_on_design(x, reduce=None)

        assert y.shape == (1, 1, minimal_kwargs["num_classes"])

    def test_target_tracks_subset(self, minimal_kwargs):
        """Selecting specific tracks reduces the last dimension."""
        model = DilatedCNN(**minimal_kwargs)
        model.eval()

        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 128)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        with torch.no_grad():
            y = model.predict_on_design(x, target_tracks=[0], reduce="mean")

        assert y.shape == (1, 1)

    def test_full_length_design(self, minimal_kwargs):
        """Design length == input_length should work (no padding needed)."""
        model = DilatedCNN(**minimal_kwargs)
        model.eval()

        x = (
            torch.nn.functional.one_hot(
                torch.randint(0, NUM_BASES, (1, minimal_kwargs["input_length"])), num_classes=NUM_BASES
            )
            .float()
            .permute(0, 2, 1)
        )

        with torch.no_grad():
            y = model.predict_on_design(x, reduce="mean")

        assert y.shape == (1, minimal_kwargs["num_classes"])

    def test_predict_on_design_gradient_flow(self, minimal_kwargs):
        """Gradients must flow through predict_on_design for Ledidi to work."""
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 128)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
            .requires_grad_(True)
        )

        y = model.predict_on_design(x, reduce="mean", padding_mode="N")
        loss = y.sum()
        loss.backward()

        assert x.grad is not None, "No gradient on input — forward_onehot likely uses argmax"
        assert x.grad.norm().item() > 0, "Gradient is zero — model is not differentiable through design path"

    def test_forward_onehot_matches_forward(self, minimal_kwargs):
        """forward_onehot and forward must produce identical outputs on the same input."""
        model = DilatedCNN(**minimal_kwargs)
        model.eval()

        seq_len = minimal_kwargs["input_length"]
        indices = torch.randint(0, NUM_BASES, (2, seq_len))
        x_onehot = torch.nn.functional.one_hot(indices, num_classes=NUM_BASES).float()  # (B, L, NUM_BASES)

        with torch.no_grad():
            y_forward = model.forward(indices)  # integer path
            y_onehot = model.forward_onehot(x_onehot)  # one-hot path

        torch.testing.assert_close(y_forward, y_onehot, atol=1e-5, rtol=1e-5)


class TestContentMaskGAP:
    """Masked global-average-pooling: fill positions excluded when a content_mask is given."""

    @staticmethod
    def _n_padded_seq(seq_len: int, content_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Centre ``content_len`` real bases in ``seq_len``, N-padding the rest.

        Returns the integer sequence ``(1, seq_len)`` and its content mask ``(1, seq_len)``
        (``True`` on the real bases). N padding leaves no ``-1`` in the sequence, so the
        mask — not ``seq == -1`` — is what distinguishes fill from content.
        """
        left = (seq_len - content_len) // 2
        seq = torch.full((1, seq_len), N_INDEX, dtype=torch.long)
        seq[:, left : left + content_len] = torch.randint(0, 4, (1, content_len))
        mask = torch.zeros(1, seq_len, dtype=torch.bool)
        mask[:, left : left + content_len] = True
        return seq, mask

    def test_model_declares_it_consumes_content_mask(self, minimal_kwargs):
        assert DilatedCNN(**minimal_kwargs).consumes_content_mask is True

    def test_wrong_shaped_content_mask_raises_value_error(self, minimal_kwargs):
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        seq = torch.randint(0, 4, (2, minimal_kwargs["input_length"]))
        bad_mask = torch.ones(2, minimal_kwargs["input_length"] + 1, dtype=torch.bool)
        with pytest.raises(ValueError, match="content_mask"):
            model(seq, content_mask=bad_mask)

    def test_none_mask_is_backwards_compatible(self, minimal_kwargs):
        """content_mask=None gives the plain (unmasked) mean GAP exactly."""
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        seq = torch.randint(0, 4, (2, minimal_kwargs["input_length"]))
        with torch.no_grad():
            torch.testing.assert_close(model(seq), model(seq, content_mask=None))

    def test_all_content_mask_equals_unmasked(self, minimal_kwargs):
        """Full-window inputs (all-True mask) are unchanged: masked mean == plain mean."""
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        seq = torch.randint(0, 4, (2, minimal_kwargs["input_length"]))
        full_mask = torch.ones(2, minimal_kwargs["input_length"], dtype=torch.bool)
        with torch.no_grad():
            torch.testing.assert_close(model(seq), model(seq, content_mask=full_mask))

    def test_padded_gap_de_diluted_and_matches_manual(self, minimal_kwargs):
        """For an N-padded input the masked GAP differs from the diluted one
        and matches a manual mean over the content-aligned feature positions only."""
        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        seq, content_mask = self._n_padded_seq(minimal_kwargs["input_length"], content_len=64)

        # Capture the pre-GAP features from the unmasked pass (features are identical
        # with or without a mask; only the pooling reduction changes). The hook must
        # return None so it does not replace the pool's output.
        captured: dict[str, torch.Tensor] = {}

        def _capture_gap_input(_module, inputs, _output):
            captured["feat"] = inputs[0]

        handle = model.gap.register_forward_hook(_capture_gap_input)
        with torch.no_grad():
            unmasked = model(seq)
        handle.remove()
        with torch.no_grad():
            masked = model(seq, content_mask=content_mask)

        assert not torch.allclose(masked, unmasked), "Masked GAP should de-dilute a padded input"

        # No first_pool in minimal_kwargs → features are a symmetric centre crop of the
        # input, so the aligned mask is the centre crop of the bp content mask.
        feat = captured["feat"]  # (1, C, Lf)
        lf = feat.size(2)
        crop = (minimal_kwargs["input_length"] - lf) // 2
        aligned = content_mask[:, crop : crop + lf].unsqueeze(1)
        pooled = masked_mean(feat, aligned, dim=2)
        expected = model.output_linear(pooled)
        if model.output_activation is not None:
            expected = model.output_activation(expected)
        expected = expected.unsqueeze(1)
        torch.testing.assert_close(masked, expected)

    def test_forward_onehot_masked_matches_forward_masked(self, minimal_kwargs):
        """The mask threads identically through the integer and one-hot paths."""
        from regrex.utils.sequence_encoding import indices_to_onehot

        model = DilatedCNN(**minimal_kwargs)
        model.eval()
        seq, content_mask = self._n_padded_seq(minimal_kwargs["input_length"], content_len=64)
        x_onehot = indices_to_onehot(seq)  # (B, L, 4); N padding → all-zero rows
        with torch.no_grad():
            y_int = model.forward(seq, content_mask=content_mask)
            y_oh = model.forward_onehot(x_onehot, content_mask=content_mask)
        torch.testing.assert_close(y_int, y_oh, atol=1e-5, rtol=1e-5)

    def test_parameterized_first_pool_with_mask_raises(self, minimal_kwargs):
        """Reusing first_pool on the mask is only valid if the pool is parameter-free.

        A parameterized pool (e.g. a strided conv) would apply learned weights to the 0/1
        mask and silently corrupt it, so threading a content_mask through one must fail loudly.
        """
        model = DilatedCNN(**minimal_kwargs)
        model.first_pool = torch.nn.Conv1d(model.first_conv.out_channels, model.first_conv.out_channels, 3)
        model.eval()
        seq, content_mask = self._n_padded_seq(minimal_kwargs["input_length"], content_len=64)
        with pytest.raises(ValueError, match="parameter-free"):
            model(seq, content_mask=content_mask)

    @pytest.mark.parametrize(
        "pool",
        [
            {"_target_": "torch.nn.MaxPool1d", "kernel_size": 2},
            {"_target_": "torch.nn.AvgPool1d", "kernel_size": 4, "stride": 2},
            {"_target_": "torch.nn.LPPool1d", "norm_type": 2, "kernel_size": 2},
        ],
        ids=["max", "avg", "lp"],
    )
    def test_mask_downsampling_never_calls_the_pool_module(self, pool):
        """The mask shrinks like the features but never passes through ``first_pool`` itself.

        Attribution hooks on the pool module (tangermeme's DeepLIFT rule for MaxPool1d)
        record every call; a second call carrying the single-channel mask would overwrite
        the feature activations and break the backward pass.
        """
        model = DilatedCNN(**_minimal_kwargs(first_conv_pool=pool))
        model.eval()
        seq, content_mask = self._n_padded_seq(model.input_length, content_len=128)
        calls: list[torch.Size] = []
        handle = model.first_pool.register_forward_hook(lambda _m, inputs, _out: calls.append(inputs[0].shape))

        with torch.no_grad():
            masked = model(seq, content_mask=content_mask)
            unmasked = model(seq)
        handle.remove()

        assert len(calls) == 2 and all(shape[1] == model.first_conv.out_channels for shape in calls), (
            "first_pool must see only the feature maps, once per forward"
        )
        assert torch.isfinite(masked).all()
        assert not torch.allclose(masked, unmasked), "the downsampled mask must still reach the GAP"

    def test_mask_downsampling_walks_a_sequential_pool_without_calling_its_children(self):
        """A ``Sequential`` pool's children carry the hooks; the mask must not pass through them either."""
        pool = {"_target_": "torch.nn.Sequential", "_args_": [{"_target_": "torch.nn.MaxPool1d", "kernel_size": 2}]}
        model = DilatedCNN(**_minimal_kwargs(first_conv_pool=pool))
        model.eval()
        seq, content_mask = self._n_padded_seq(model.input_length, content_len=128)
        calls: list[torch.Size] = []
        handle = model.first_pool[0].register_forward_hook(lambda _m, inputs, _out: calls.append(inputs[0].shape))

        with torch.no_grad():
            masked = model(seq, content_mask=content_mask)
            unmasked = model(seq)
        handle.remove()

        assert len(calls) == 2 and all(shape[1] == model.first_conv.out_channels for shape in calls)
        assert torch.isfinite(masked).all()
        assert not torch.allclose(masked, unmasked)

    def test_mask_downsampling_refuses_another_composite_pool(self):
        """A composite whose forward calls its children would run their hooks on the mask."""

        class _PoolHolder(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.inner = torch.nn.MaxPool1d(2)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.inner(x)

        model = DilatedCNN(**_minimal_kwargs(first_conv_pool={"_target_": "torch.nn.MaxPool1d", "kernel_size": 2}))
        model.first_pool = _PoolHolder()
        model.eval()
        seq, content_mask = self._n_padded_seq(model.input_length, content_len=128)
        with torch.no_grad():
            assert torch.isfinite(model(seq)).all()  # without a mask the pool is simply called
            with pytest.raises(TypeError, match="child modules"):
                model(seq, content_mask=content_mask)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="mixed-device test needs CUDA")
    def test_cpu_content_mask_with_gpu_sequence(self, minimal_kwargs):
        """A CPU content_mask must be moved onto the sequence's device, not error out."""
        model = DilatedCNN(**minimal_kwargs).cuda()
        model.eval()
        seq, content_mask = self._n_padded_seq(minimal_kwargs["input_length"], content_len=64)
        with torch.no_grad():
            out = model(seq.cuda(), content_mask=content_mask)  # mask stays on CPU
        assert out.is_cuda


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"n_dil_layers": 3, "filter_size": 5},
        {"first_conv_pool": {"_target_": "torch.nn.MaxPool1d", "kernel_size": 3, "stride": 2, "padding": 1}},
        {"first_conv_pool": {"_target_": "torch.nn.AvgPool1d", "kernel_size": 4, "stride": 3}},
    ],
)
def test_declared_minimum_input_length_is_the_shortest_input_forward_accepts(overrides: dict) -> None:
    def runs(length: int) -> bool:
        model = DilatedCNN(**_minimal_kwargs(input_length=length, **overrides)).eval()
        try:
            with torch.no_grad():
                model(torch.zeros(1, length, dtype=torch.long))
        except RuntimeError:
            return False
        return True

    minimum = DilatedCNN.geometry_constraints(_minimal_kwargs(**overrides)).min_input_length
    assert minimum is not None and runs(minimum) and not runs(minimum - 1)
    assert DilatedCNN(**_minimal_kwargs(input_length=minimum, **overrides)).min_input_length == minimum
    violations = DilatedCNN.geometry_constraints(_minimal_kwargs(**overrides)).violations(
        input_length=minimum - 1, bin_size=1, output_bins=1
    )
    assert violations == [
        f"input_length={minimum - 1} bp is below the architectural minimum {minimum} bp; "
        f"use an input of at least {minimum} bp."
    ]


def test_unknown_first_pool_declares_no_minimum() -> None:
    pool = {"_target_": "torch.nn.AdaptiveMaxPool1d", "output_size": 64}
    assert DilatedCNN.geometry_constraints(_minimal_kwargs(first_conv_pool=pool)).min_input_length is None
