"""PyTorch reimplementation of CRESted's ``dilated_cnn`` (ChromBPNet-like) zoo model.

This is a faithful port of ``crested.tl.zoo.dilated_cnn`` (a Keras model) so the
architecture can be trained and used through this repo's PyTorch pipeline.
The original is a peak-regression CNN: a wide first convolution followed by
``n_dil_layers`` dilated residual convolutions, global average pooling, and a
dense output head.

Fidelity notes (matching the Keras original)
--------------------------------------------
* Conv/dense kernels use ``he_normal`` initialization (Keras ``kernel_initializer``);
  ported as ``kaiming_normal_`` with fan-in / ReLU gain.
* BatchNorm uses Keras defaults: ``epsilon=1e-3`` and ``momentum=0.9`` (Keras
  momentum is the running-stat decay, so the PyTorch ``momentum`` is ``1 - 0.9 = 0.1``).
* Activations are referenced by name (``"gelu"``, ``"relu"``, ``"softplus"``) exactly
  as in CRESted, not via Hydra ``_target_`` sub-modules.
* The Keras layers use ``kernel_regularizer=l2(...)``; the PyTorch equivalent is
  ``weight_decay`` in the optimizer. To match CRESted's ``1e-5``, set
  ``optimizer.weight_decay: 1e-5`` in ``conf/optimizer/*.yaml``.

For a more configurable (non-CRESted-specific) dilated CNN, see
:class:`~enhancerdesigner.models.dilated_cnn.DilatedCNN`.
"""

from typing import cast

import torch
import torch.nn as nn

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

logger = setup_logger(__name__)

# Keras BatchNormalization defaults (see fidelity notes above).
_KERAS_BN_EPS = 1e-3
_KERAS_BN_MOMENTUM = 0.1  # PyTorch momentum == 1 - Keras momentum (0.9)


def _activation(name: str) -> nn.Module:
    """Map a CRESted activation name to its PyTorch module.

    Mirrors ``crested.tl.zoo.utils.activate``. ``"gelu"`` is the exact (erf) GELU,
    matching ``keras.layers.Activation("gelu")``.
    """
    activations: dict[str, type[nn.Module]] = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "swish": nn.SiLU,
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
        "softplus": nn.Softplus,
    }
    if name not in activations:
        msg = f'Unrecognized activation "{name}". Supported: {sorted(activations)}.'
        logger.error(msg)
        raise ValueError(msg)
    return activations[name]()


class CrestedDilatedCNN(BaseModel):
    """CRESted ``dilated_cnn`` peak-regression model, reimplemented in PyTorch.

    Predicts a scalar accessibility value per output track from a one-hot DNA
    sequence. The architecture is fixed to match CRESted; only its documented
    hyperparameters are configurable.

    Parameters
    ----------
    seq_len
        Input sequence length in base pairs.
    num_classes
        Number of output tracks (cell types).
    target_names
        Names of the output tracks (``len == num_classes``).
    first_conv_filters
        Number of filters in the first convolutional layer.
    first_conv_filter_size
        Kernel size of the first convolutional layer.
    first_conv_pool_size
        Max-pool size after the first conv. ``<= 1`` disables pooling (CRESted default 0).
    first_conv_activation
        Activation name after the first conv.
    first_conv_dropout
        Dropout rate after the first conv.
    n_dil_layers
        Number of dilated residual convolution layers.
    num_filters
        Number of filters in the dilated layers.
    filter_size
        Kernel size in the dilated layers.
    activation
        Activation name in the dilated layers. ``"none"`` disables activation.
    output_activation
        Activation name on the dense output head.
    dropout
        Dropout rate in the dilated layers. ``<= 0`` disables dropout.
    batch_norm
        Whether to apply batch normalization.
    dense_bias
        Whether the output dense layer has a bias term.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        num_classes: int,
        target_names: list[str],
        first_conv_filters: int = 512,
        first_conv_filter_size: int = 5,
        first_conv_pool_size: int = 0,
        first_conv_activation: str = "gelu",
        first_conv_dropout: float = 0.1,
        n_dil_layers: int = 8,
        num_filters: int = 512,
        filter_size: int = 3,
        activation: str = "relu",
        output_activation: str = "softplus",
        dropout: float = 0.1,
        batch_norm: bool = True,
        dense_bias: bool = True,
    ):
        super().__init__()

        if len(target_names) != num_classes:
            msg = f"target_names has {len(target_names)} entries but num_classes={num_classes}."
            logger.error(msg)
            raise ValueError(msg)

        self._seq_len = seq_len
        self._num_classes = num_classes
        self._target_names = list(target_names)
        self._dropout_rate = dropout
        self._dil_activation = activation
        self.num_input_channels = 4  # one-hot encoded DNA

        # ----- first convolutional block (padding="same", no dilation) -----
        self.first_conv = nn.Conv1d(
            in_channels=self.num_input_channels,
            out_channels=first_conv_filters,
            kernel_size=first_conv_filter_size,
            stride=1,
            padding="same",
            bias=False,
        )
        self.first_bn = (
            nn.BatchNorm1d(first_conv_filters, eps=_KERAS_BN_EPS, momentum=_KERAS_BN_MOMENTUM) if batch_norm else None
        )
        self.first_activation = _activation(first_conv_activation)
        self.first_pool = nn.MaxPool1d(kernel_size=first_conv_pool_size) if first_conv_pool_size > 1 else None
        self.first_dropout = nn.Dropout(first_conv_dropout) if first_conv_dropout > 0 else None

        # ----- dilated residual convolutions (padding="valid", dilation 2**i) -----
        self.dil_layers = nn.ModuleList()
        for i in range(1, n_dil_layers + 1):
            layer = nn.ModuleDict()
            layer["conv"] = nn.Conv1d(
                in_channels=first_conv_filters if i == 1 else num_filters,
                out_channels=num_filters,
                kernel_size=filter_size,
                stride=1,
                padding=0,  # "valid"
                bias=False,
                dilation=2**i,
            )
            if batch_norm:
                layer["bn"] = nn.BatchNorm1d(num_filters, eps=_KERAS_BN_EPS, momentum=_KERAS_BN_MOMENTUM)
            if activation != "none":
                layer["activation"] = _activation(activation)
            self.dil_layers.append(layer)

        # ----- output head: GAP -> dense -> activation -----
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.output_linear = nn.Linear(num_filters, num_classes, bias=dense_bias)
        self.output_activation = _activation(output_activation)

        self._init_weights()

    def _init_weights(self) -> None:
        """Apply ``he_normal`` (Keras) init to conv/dense kernels."""
        for module in self.modules():
            if isinstance(module, nn.Conv1d | nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @target_names.setter
    def target_names(self, value: list[str]) -> None:
        self._target_names = value

    @property
    def input_length(self) -> int:
        return self._seq_len

    @property
    def bin_size(self) -> int:
        """GAP pooling yields a scalar per track, so ``bin_size == 1``."""
        return 1

    @property
    def output_bins(self) -> int:
        return 1

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """Named module groups for selective freezing during finetuning."""
        return {
            "backbone": ["first_conv", "dil_layers"],
            "conv_blocks": ["dil_layers"],
            "head": ["output_linear"],
        }

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on integer-encoded input ``(B, L)`` → ``(B, 1, num_classes)``."""
        x = indices_to_onehot(x)  # (B, L) -> (B, L, 4)
        assert x.dim() == 3 and x.size(1) == self._seq_len, f"Expected (B, {self._seq_len}, 4), got {x.shape}"
        return self._forward_onehot(x.transpose(1, 2))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:  # noqa: ARG002
        """Forward pass on one-hot input ``(B, L, 4)`` (differentiable design path)."""
        return self._forward_onehot(x.transpose(1, 2))

    def _forward_onehot(self, x: torch.Tensor) -> torch.Tensor:
        """Shared conv stack on channels-first one-hot input ``(B, 4, L)``."""
        # First conv block
        x = self.first_conv(x)
        if self.first_bn is not None:
            x = self.first_bn(x)
        x = self.first_activation(x)
        if self.first_pool is not None:
            x = self.first_pool(x)
        if self.first_dropout is not None:
            x = self.first_dropout(x)

        # Dilated residual layers with symmetric cropping
        for layer in self.dil_layers:
            layer = cast(nn.ModuleDict, layer)
            conv_x = layer["conv"](x)
            if "bn" in layer:
                conv_x = layer["bn"](conv_x)
            if "activation" in layer:
                conv_x = layer["activation"](conv_x)

            x_len, conv_x_len = x.size(2), conv_x.size(2)
            assert (x_len - conv_x_len) % 2 == 0, "Cropping amount is not even."
            crop = (x_len - conv_x_len) // 2
            x = conv_x + x[:, :, crop : crop + conv_x_len]  # residual add

            if self._dropout_rate > 0:
                x = nn.functional.dropout(x, p=self._dropout_rate, training=self.training)

        # GAP -> dense -> activation
        x = self.gap(x).squeeze(-1)  # (B, num_filters)
        x = self.output_linear(x)  # (B, num_classes)
        x = self.output_activation(x)
        return x.unsqueeze(1)  # (B, 1, num_classes)


def create_crested_dilated_cnn(
    target_names: list[str] | dict[str, list[str]],
    species_list: list[str] | None = None,  # noqa: ARG001 — API parity with other factories
    **model_config,
) -> CrestedDilatedCNN:
    """Factory for :class:`CrestedDilatedCNN`; infers ``num_classes`` from ``target_names``."""
    if isinstance(target_names, dict):
        msg = "CrestedDilatedCNN does not support multi-species target_names (dict); pass a flat list."
        logger.error(msg)
        raise NotImplementedError(msg)

    return CrestedDilatedCNN(
        num_classes=len(target_names),
        target_names=target_names,
        **model_config,
    )
