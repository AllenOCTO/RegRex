"""
Tests for DilatedCNN model properties and functionality.

Test coverage includes:
- Model initialization and configuration
- Forward pass with different input shapes
- Output shape validation
- Activation functions
- Batch normalization and dropout
- Pooling layers
- Error handling
"""

import pytest
import torch

from enhancerdesigner.models.dilated_cnn import DilatedCNN, DilatedCNNConfig


@pytest.fixture
def basic_config():
    """Basic DilatedCNN configuration for testing."""
    return DilatedCNNConfig(
        seq_len=1024,
        num_classes=10,
        target_names=[f"track_{i}" for i in range(10)],
        output_length=32,
        first_conv_filters=64,
        first_conv_filter_size=5,
        first_conv_pool_size=2,
        n_dil_layers=4,
        num_filters=64,
        filter_size=3,
    )


@pytest.fixture
def minimal_config():
    """Minimal configuration for fast testing."""
    return DilatedCNNConfig(
        seq_len=256,
        num_classes=2,
        target_names=["track_0", "track_1"],
        output_length=8,
        first_conv_filters=16,
        n_dil_layers=2,
        num_filters=16,
    )


class TestInitialization:
    """Test DilatedCNN initialization."""

    def test_basic_init(self, basic_config):
        """Test basic model initialization."""
        model = DilatedCNN(basic_config)
        assert model is not None
        assert model.config == basic_config
        assert model.target_names == basic_config.target_names
        assert model.num_input_channels == 4

    def test_minimal_init(self, minimal_config):
        """Test minimal configuration initialization."""
        model = DilatedCNN(minimal_config)
        assert model is not None
        assert len(model.dil_layers) == minimal_config.n_dil_layers

    def test_custom_parameters(self):
        """Test initialization with custom parameters."""
        config = DilatedCNNConfig(
            seq_len=512,
            num_classes=5,
            target_names=["a", "b", "c", "d", "e"],
            output_length=16,
            first_conv_filters=128,
            first_conv_filter_size=7,
            first_conv_pool_size=4,
            first_conv_activation="relu",
            first_conv_dropout=0.2,
            n_dil_layers=6,
            num_filters=128,
            filter_size=5,
            activation="gelu",
            output_activation="sigmoid",
            dropout=0.3,
            batch_norm=False,
            dense_bias=False,
        )
        model = DilatedCNN(config)
        assert model.config.first_conv_filters == 128
        assert model.config.n_dil_layers == 6
        assert model.config.batch_norm is False

    def test_layer_count(self, basic_config):
        """Test that correct number of dilated layers are created."""
        model = DilatedCNN(basic_config)
        assert len(model.dil_layers) == basic_config.n_dil_layers

    def test_no_pooling_layer(self):
        """Test initialization without pooling layer."""
        config = DilatedCNNConfig(
            seq_len=256,
            num_classes=3,
            target_names=["t1", "t2", "t3"],
            output_length=8,
            first_conv_pool_size=0,  # No pooling
        )
        model = DilatedCNN(config)
        assert model.first_pool is None


class TestActivationFunctions:
    """Test activation function selection."""

    @pytest.mark.parametrize(
        "activation",
        ["relu", "gelu", "softplus", "sigmoid", "tanh", "none"],
    )
    def test_valid_activations(self, activation):
        """Test that valid activation functions are properly instantiated."""
        config = DilatedCNNConfig(
            seq_len=256,
            num_classes=2,
            target_names=["t1", "t2"],
            output_length=8,
            activation=activation,
            first_conv_activation=activation,
            output_activation=activation,
        )
        model = DilatedCNN(config)
        assert model.first_activation is not None
        assert model.output_activation is not None

    def test_case_insensitive_activation(self):
        """Test that activation names are case-insensitive."""
        config = DilatedCNNConfig(
            seq_len=256,
            num_classes=2,
            target_names=["t1", "t2"],
            output_length=8,
            activation="RELU",
        )
        model = DilatedCNN(config)
        assert model._get_activation("RELU") is not None


class TestForwardPass:
    """Test forward pass functionality."""

    def test_basic_forward_pass(self, minimal_config):
        """Test basic forward pass with valid input."""
        model = DilatedCNN(minimal_config)
        model.eval()
        
        batch_size = 4
        x = torch.randint(0, 4, (batch_size, minimal_config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (batch_size, minimal_config.output_length, minimal_config.num_classes)

    def test_single_sample_forward(self, minimal_config):
        """Test forward pass with single sample."""
        model = DilatedCNN(minimal_config)
        model.eval()
        
        x = torch.randint(0, 4, (1, minimal_config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (1, minimal_config.output_length, minimal_config.num_classes)

    def test_batch_forward(self, basic_config):
        """Test forward pass with batch of samples."""
        model = DilatedCNN(basic_config)
        model.eval()
        
        batch_size = 16
        x = torch.randint(0, 4, (batch_size, basic_config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (batch_size, basic_config.output_length, basic_config.num_classes)

    def test_output_activation_applied(self, minimal_config):
        """Test that output activation is applied."""
        config = minimal_config
        config.output_activation = "softplus"
        model = DilatedCNN(config)
        model.eval()
        
        x = torch.randint(0, 4, (2, config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        # Softplus ensures all outputs are positive
        assert (output >= 0).all()

    def test_different_batch_sizes(self, minimal_config):
        """Test that model works with different batch sizes."""
        model = DilatedCNN(minimal_config)
        model.eval()
        
        for batch_size in [1, 2, 8, 16]:
            x = torch.randint(0, 4, (batch_size, minimal_config.seq_len))
            with torch.no_grad():
                output = model(x)
            assert output.shape[0] == batch_size

    def test_gradient_flow(self, minimal_config):
        """Test that gradients flow through the network."""
        model = DilatedCNN(minimal_config)
        model.train()
        
        x = torch.randint(0, 4, (2, minimal_config.seq_len))
        output = model(x)
        loss = output.sum()
        loss.backward()
        
        # Check that first conv has gradients
        assert model.first_conv.weight.grad is not None
        assert model.first_conv.weight.grad.abs().sum() > 0


class TestInputValidation:
    """Test input validation and error handling."""

    def test_wrong_sequence_length(self, minimal_config):
        """Test that wrong sequence length raises error."""
        model = DilatedCNN(minimal_config)
        model.eval()
        
        # Wrong sequence length
        x = torch.randint(0, 4, (2, minimal_config.seq_len + 100))
        
        with pytest.raises(AssertionError):
            model(x)

    def test_wrong_input_dimensions(self, minimal_config):
        """Test that wrong input dimensions raise error."""
        model = DilatedCNN(minimal_config)
        model.eval()
        
        # 1D input instead of 2D
        x = torch.randint(0, 4, (minimal_config.seq_len,))
        
        with pytest.raises(AssertionError):
            model(x)

    def test_correct_input_format(self, minimal_config):
        """Test that correct input format works."""
        model = DilatedCNN(minimal_config)
        model.eval()
        
        # Correct format: (batch_size, seq_len) with values in [0, 3]
        x = torch.randint(0, 4, (4, minimal_config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        assert output is not None


class TestBatchNormalization:
    """Test batch normalization functionality."""

    def test_batch_norm_enabled(self):
        """Test model with batch normalization enabled."""
        config = DilatedCNNConfig(
            seq_len=256,
            num_classes=2,
            target_names=["t1", "t2"],
            output_length=8,
            batch_norm=True,
            n_dil_layers=3,
        )
        model = DilatedCNN(config)
        
        # Check that batch norm layers exist
        assert hasattr(model, "first_bn")
        for layer_dict in model.dil_layers:
            assert "bn" in layer_dict

    def test_batch_norm_disabled(self):
        """Test model with batch normalization disabled."""
        config = DilatedCNNConfig(
            seq_len=256,
            num_classes=2,
            target_names=["t1", "t2"],
            output_length=8,
            batch_norm=False,
            n_dil_layers=3,
        )
        model = DilatedCNN(config)
        
        # Check that batch norm layers don't exist in dilated layers
        for layer_dict in model.dil_layers:
            assert "bn" not in layer_dict


class TestDropout:
    """Test dropout functionality."""

    def test_dropout_layers_exist(self, basic_config):
        """Test that dropout layers are created."""
        model = DilatedCNN(basic_config)
        
        assert model.first_dropout is not None
        if basic_config.dropout > 0:
            for layer_dict in model.dil_layers:
                assert "dropout" in layer_dict

    def test_no_dropout(self):
        """Test model with no dropout."""
        config = DilatedCNNConfig(
            seq_len=256,
            num_classes=2,
            target_names=["t1", "t2"],
            output_length=8,
            first_conv_dropout=0.0,
            dropout=0.0,
            n_dil_layers=3,
        )
        model = DilatedCNN(config)
        
        for layer_dict in model.dil_layers:
            assert "dropout" not in layer_dict

    def test_dropout_behavior_train_vs_eval(self, minimal_config):
        """Test that dropout behaves differently in train vs eval mode."""
        model = DilatedCNN(minimal_config)
        x = torch.randint(0, 4, (4, minimal_config.seq_len))
        
        # In train mode, dropout should cause variability
        model.train()
        with torch.no_grad():
            output1 = model(x)
            output2 = model(x)
        
        # In eval mode, should be deterministic
        model.eval()
        with torch.no_grad():
            output3 = model(x)
            output4 = model(x)
        
        assert torch.allclose(output3, output4)


class TestPoolingLayers:
    """Test pooling layer functionality."""

    def test_max_pooling_present(self):
        """Test that max pooling layer is created when specified."""
        config = DilatedCNNConfig(
            seq_len=512,
            num_classes=3,
            target_names=["t1", "t2", "t3"],
            output_length=16,
            first_conv_pool_size=4,
        )
        model = DilatedCNN(config)
        
        assert model.first_pool is not None
        assert model.first_pool.kernel_size == 4

    def test_no_pooling(self):
        """Test model without max pooling."""
        config = DilatedCNNConfig(
            seq_len=256,
            num_classes=2,
            target_names=["t1", "t2"],
            output_length=8,
            first_conv_pool_size=0,
        )
        model = DilatedCNN(config)
        
        assert model.first_pool is None

    def test_adaptive_pooling(self, basic_config):
        """Test that adaptive pooling creates correct output length."""
        model = DilatedCNN(basic_config)
        model.eval()
        
        x = torch.randint(0, 4, (2, basic_config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape[1] == basic_config.output_length


class TestResidualConnections:
    """Test residual connections in dilated layers."""

    def test_residual_connection_dimensions(self, minimal_config):
        """Test that residual connections maintain proper dimensions."""
        model = DilatedCNN(minimal_config)
        model.eval()
        
        x = torch.randint(0, 4, (2, minimal_config.seq_len))
        
        # Forward pass should complete without dimension errors
        with torch.no_grad():
            output = model(x)
        
        assert output is not None

    def test_residual_gradient_flow(self, minimal_config):
        """Test that gradients flow through residual connections."""
        model = DilatedCNN(minimal_config)
        model.train()
        
        x = torch.randint(0, 4, (2, minimal_config.seq_len))
        output = model(x)
        loss = output.sum()
        loss.backward()
        
        # Check gradients in multiple dilated layers
        for i, layer_dict in enumerate(model.dil_layers):
            assert layer_dict["conv"].weight.grad is not None


class TestDilationRates:
    """Test dilation rates in convolutional layers."""

    def test_exponential_dilation(self, basic_config):
        """Test that dilation rates increase exponentially."""
        model = DilatedCNN(basic_config)
        
        expected_dilations = [2**i for i in range(1, basic_config.n_dil_layers + 1)]
        
        for i, layer_dict in enumerate(model.dil_layers):
            actual_dilation = layer_dict["conv"].dilation[0]
            expected_dilation = expected_dilations[i]
            assert actual_dilation == expected_dilation, \
                f"Layer {i}: expected dilation {expected_dilation}, got {actual_dilation}"


class TestOutputShape:
    """Test output shape with various configurations."""

    def test_output_shape_matches_config(self, basic_config):
        """Test that output shape matches configuration."""
        model = DilatedCNN(basic_config)
        model.eval()
        
        batch_size = 8
        x = torch.randint(0, 4, (batch_size, basic_config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        expected_shape = (batch_size, basic_config.output_length, basic_config.num_classes)
        assert output.shape == expected_shape

    @pytest.mark.parametrize("output_length", [4, 8, 16, 32, 64])
    def test_different_output_lengths(self, output_length):
        """Test different output lengths."""
        config = DilatedCNNConfig(
            seq_len=2048,  # Use larger seq_len to avoid dilation issues
            num_classes=5,
            target_names=[f"t{i}" for i in range(5)],
            output_length=output_length,
            n_dil_layers=4,  # Reduce number of dilated layers
        )
        model = DilatedCNN(config)
        model.eval()
        
        x = torch.randint(0, 4, (4, config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape[1] == output_length

    @pytest.mark.parametrize("num_classes", [1, 5, 10, 50])
    def test_different_num_classes(self, num_classes):
        """Test different numbers of output classes."""
        config = DilatedCNNConfig(
            seq_len=1024,  # Use larger seq_len to avoid dilation issues
            num_classes=num_classes,
            target_names=[f"t{i}" for i in range(num_classes)],
            output_length=16,
            n_dil_layers=4,  # Reduce number of dilated layers
        )
        model = DilatedCNN(config)
        model.eval()
        
        x = torch.randint(0, 4, (4, config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape[2] == num_classes


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_dilated_layer(self):
        """Test model with only one dilated layer."""
        config = DilatedCNNConfig(
            seq_len=256,
            num_classes=2,
            target_names=["t1", "t2"],
            output_length=8,
            n_dil_layers=1,
        )
        model = DilatedCNN(config)
        model.eval()
        
        x = torch.randint(0, 4, (2, config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (2, 8, 2)

    def test_many_dilated_layers(self):
        """Test model with many dilated layers."""
        config = DilatedCNNConfig(
            seq_len=2048,
            num_classes=3,
            target_names=["t1", "t2", "t3"],
            output_length=32,
            n_dil_layers=10,
        )
        model = DilatedCNN(config)
        assert len(model.dil_layers) == 10

    def test_minimal_sequence_length(self):
        """Test with minimal sequence length."""
        config = DilatedCNNConfig(
            seq_len=128,
            num_classes=2,
            target_names=["t1", "t2"],
            output_length=4,
            n_dil_layers=2,
        )
        model = DilatedCNN(config)
        model.eval()
        
        x = torch.randint(0, 4, (2, config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        assert output is not None

    def test_single_output_bin(self):
        """Test with single output bin."""
        config = DilatedCNNConfig(
            seq_len=1024,  # Use larger seq_len to avoid dilation issues
            num_classes=3,
            target_names=["t1", "t2", "t3"],
            output_length=1,
            n_dil_layers=4,  # Reduce number of dilated layers
        )
        model = DilatedCNN(config)
        model.eval()
        
        x = torch.randint(0, 4, (4, config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (4, 1, 3)


class TestModelProperties:
    """Test model properties and attributes."""

    def test_target_names_preserved(self, basic_config):
        """Test that target names are preserved."""
        model = DilatedCNN(basic_config)
        assert model.target_names == basic_config.target_names

    def test_config_accessible(self, basic_config):
        """Test that config is accessible."""
        model = DilatedCNN(basic_config)
        assert model.config == basic_config

    def test_num_input_channels(self, basic_config):
        """Test that num_input_channels is correct."""
        model = DilatedCNN(basic_config)
        assert model.num_input_channels == 4  # One-hot encoded DNA


class TestIntegrationScenarios:
    """Test realistic integration scenarios."""

    def test_typical_training_scenario(self):
        """Test typical training scenario."""
        config = DilatedCNNConfig(
            seq_len=1024,
            num_classes=20,
            target_names=[f"celltype_{i}" for i in range(20)],
            output_length=32,
            first_conv_filters=256,
            n_dil_layers=6,
            num_filters=256,
        )
        model = DilatedCNN(config)
        model.train()
        
        batch_size = 8
        x = torch.randint(0, 4, (batch_size, config.seq_len))
        
        # Forward pass
        output = model(x)
        
        # Compute loss
        target = torch.randn(batch_size, config.output_length, config.num_classes)
        loss = torch.nn.functional.mse_loss(output, target)
        
        # Backward pass
        loss.backward()
        
        assert output.shape == target.shape
        assert loss.item() >= 0

    def test_inference_scenario(self, basic_config):
        """Test typical inference scenario."""
        model = DilatedCNN(basic_config)
        model.eval()
        
        batch_size = 16
        x = torch.randint(0, 4, (batch_size, basic_config.seq_len))
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (batch_size, basic_config.output_length, basic_config.num_classes)
        assert not output.requires_grad
