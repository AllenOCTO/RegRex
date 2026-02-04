"""PyTorch implementation of dilated CNN architecture for peak regression."""

from dataclasses import dataclass

import torch
import torch.nn as nn
from enformer_pytorch import seq_indices_to_one_hot


@dataclass
class DilatedCNNConfig:
    """
    Configuration for DilatedCNN model.

    Parameters
    ----------
    seq_len
        Width of the input region.
    num_classes
        Number of classes to predict (i.e. the number of output tracks).
    target_names
        Names of the target classes.
    output_length
        Length of the output prediction.
    first_conv_filters
        Number of filters in the first convolutional layer.
    first_conv_filter_size
        Size of the kernel in the first convolutional layer.
    first_conv_pool_size
        Size of the pooling kernel in the first convolutional layer.
    first_conv_activation
        Activation function in the first convolutional layer.
    first_conv_dropout
        Dropout rate for the first convolutional layer.
    n_dil_layers
        Number of dilated convolutional layers.
    num_filters
        Number of filters in the dilated convolutional layers.
    filter_size
        Size of the kernel in the dilated convolutional layers.
    activation
        Activation function in the dilated convolutional layers.
    output_activation
        Activation function for the output layer.
    dropout
        Dropout rate for the dilated convolutional layers.
    batch_norm
        Whether or not to use batch normalization.
    dense_bias
        Whether or not to add a bias to the dense layer.
    """

    seq_len: int
    num_classes: int
    target_names: list[str]
    output_length: int
    first_conv_filters: int = 512
    first_conv_filter_size: int = 5
    first_conv_pool_size: int = 0
    first_conv_activation: str = "gelu"
    first_conv_dropout: float = 0.1
    n_dil_layers: int = 8
    num_filters: int = 512
    filter_size: int = 3
    activation: str = "relu"
    output_activation: str = "softplus"
    dropout: float = 0.1
    batch_norm: bool = True
    dense_bias: bool = True


# Note: Keras implementation uses kernel_regularizer=l2(1e-5) on Conv1D layers.
# PyTorch equivalent is weight_decay in the optimizer. Current config uses 1e-8.
# To match Keras exactly, set optimizer weight_decay to 1e-5 in conf/optimizer/*.yaml
class DilatedCNN(nn.Module):
    """
    PyTorch implementation of a CNN using dilated convolutions.

    Parameters
    ----------
    config
        Configuration object containing all model parameters.
    """

    def __init__(self, config: DilatedCNNConfig):
        super().__init__()

        self.config = config
        # for compatibility with Enformer implementation
        self.target_names = config.target_names
        self.num_input_channels = 4  # one-hot encoded DNA

        # First convolutional block
        self.first_conv = nn.Conv1d(
            in_channels=self.num_input_channels,
            out_channels=config.first_conv_filters,
            kernel_size=config.first_conv_filter_size,
            stride=1,
            padding="same",
            bias=False,
        )
        # PyTorch uses (1-momentum compared to keras)
        self.first_bn = nn.BatchNorm1d(config.first_conv_filters, momentum=0.1)
        self.first_activation = self._get_activation(config.first_conv_activation)

        self.first_pool = None
        if config.first_conv_pool_size > 1:
            self.first_pool = nn.MaxPool1d(
                kernel_size=config.first_conv_pool_size,
                # keras implementation uses 'same' padding
                padding=config.first_conv_pool_size // 2,
            )

        self.first_dropout = nn.Dropout(config.first_conv_dropout)

        # Dilated convolutional layers
        self.dil_layers = nn.ModuleList()
        for i in range(1, config.n_dil_layers + 1):
            layer_dict = nn.ModuleDict()

            layer_dict["conv"] = nn.Conv1d(
                in_channels=config.first_conv_filters if i == 1 else config.num_filters,
                out_channels=config.num_filters,
                kernel_size=config.filter_size,
                stride=1,
                padding=0,  # valid padding
                bias=False,
                dilation=2**i,
            )

            if config.batch_norm:
                # keras implementation uses gamma_initializer="ones"
                # not sure if that affects anything here
                # PyTorch uses (1-momentum compared to keras)
                layer_dict["bn"] = nn.BatchNorm1d(config.num_filters, momentum=0.1)

            if config.activation != "none":
                layer_dict["activation"] = self._get_activation(config.activation)

            if config.dropout > 0:
                layer_dict["dropout"] = nn.Dropout(config.dropout)

            self.dil_layers.append(layer_dict)

        # Keras implementation used GlobalAveragePooling1D which reduced the sequence dimension
        # to a single value, resulting in output shape [batch_size, num_classes]. This produced
        # a single prediction per sequence.
        # self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # Keras implementation used a Dense layer to map from num_filters to num_classes
        # self.dense = nn.Linear(config.num_filters, config.num_classes, bias=config.dense_bias)

        # New implementation: Adaptive pooling to output_length and output layer
        self.adaptive_pool = nn.AdaptiveAvgPool1d(config.output_length)
        self.output_activation = self._get_activation(config.output_activation)
        self.dense = nn.Conv1d(config.num_filters, config.num_classes, kernel_size=1, bias=config.dense_bias)

    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function by name."""
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "softplus": nn.Softplus(),
            "sigmoid": nn.Sigmoid(),
            "tanh": nn.Tanh(),
            "none": nn.Identity(),
        }
        return activations.get(activation.lower(), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Parameters
        ----------
        x
            Input tensor of shape (batch_size, seq_len, 4)

        Returns
        -------
        Output tensor of shape (batch_size, output_length, num_classes)
        """

        # use enformer_pytorch one hot encoding to be consistent with Enformer model
        x = seq_indices_to_one_hot(x, -1)

        # check input dimensions, since the model as implemented can process variable length inputs 
        assert x.dim() == 3 and x.size(1) == self.config.seq_len, (
            f"Input tensor must have shape (batch_size, seq_len, num_input_channels) \
                -> ({x.size(0)}, {self.config.seq_len}, {self.num_input_channels}), got {x.shape}"
        )

        x = x.transpose(1, 2)

        # First convolutional block
        x = self.first_conv(x)
        x = self.first_bn(x)
        x = self.first_activation(x)
        if self.first_pool is not None:
            x = self.first_pool(x)
        x = self.first_dropout(x)

        # Dilated convolutional layers with residual connections
        for layer_dict in self.dil_layers:
            conv_x = layer_dict["conv"](x)

            if "bn" in layer_dict:
                conv_x = layer_dict["bn"](conv_x)

            if "activation" in layer_dict:
                conv_x = layer_dict["activation"](conv_x)

            # Symmetric cropping to match dimensions
            # keras has a a layer keras.layers.Cropping1D which we replicate here
            # generated by copilot
            x_len = x.size(2)
            conv_x_len = conv_x.size(2)
            assert (x_len - conv_x_len) % 2 == 0, "Cropping amount is not even."
            crop_amount = (x_len - conv_x_len) // 2
            x = x[:, :, crop_amount : crop_amount + conv_x_len]

            # Residual connection
            x = conv_x + x  # keras uses keras.layers.Add()

            if "dropout" in layer_dict:
                x = layer_dict["dropout"](x)

        # Note: This implementation  differs from Keras:
        # - Keras: GlobalAveragePooling1D + Dense → [batch, num_classes] (single prediction/sequence)
        # - PyTorch: AdaptiveAvgPool1d + Conv1d → [batch, output_length, num_classes] (per-bin predictions)
        # This enables position-specific predictions for genomic applications (e.g., per-bin peak heights)
        x = self.adaptive_pool(x)  # [batch, num_filters, output_length]

        # Keras implementation used Dense layer to project from num_filters to num_classes
        # Here: Adaptive pooling to output_length and output transformation
        x = self.dense(x)  # [batch, num_classes, output_length]

        # Transpose to [batch, output_length, num_classes]
        x = x.transpose(1, 2)

        x = self.output_activation(x)

        return x
