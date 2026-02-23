"""PyTorch implementation of dilated CNN architecture for peak regression.

Note on Keras weight porting
----------------------------
The original Keras implementation uses ``kernel_regularizer=l2(1e-5)`` on Conv1D layers.
The PyTorch equivalent is ``weight_decay`` in the optimizer.
To match Keras exactly, set ``optimizer.weight_decay: 1e-5`` in ``conf/optimizer/*.yaml``.
"""

from pathlib import Path
from typing import cast

import hydra
import torch
import torch.nn as nn
from enformer_pytorch import seq_indices_to_one_hot
from omegaconf import DictConfig

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class DilatedCNN(BaseModel):
    """
    Dilated CNN for sequence-to-function prediction.

    Uses exponentially increasing dilation rates with residual connections.
    All sub-modules (activations, normalization, dropout, pooling) are
    instantiated via Hydra ``_target_`` configs so nothing is hardcoded.

    Parameters
    ----------
    seq_len
        Input sequence length in base pairs.
    num_classes
        Number of output tracks.
    target_names
        Names of the output tracks.
    output_length
        Number of output bins. 1 for scalar (GAP) prediction.
    first_conv_filters
        Number of filters in the first convolutional layer.
    first_conv_filter_size
        Kernel size for the first convolutional layer.
    first_conv_pool
        Hydra config for pooling after the first conv (e.g., MaxPool1d).
        ``null`` to disable pooling.
    first_conv_activation
        Hydra config for activation after first conv
        (e.g., ``{_target_: torch.nn.GELU}``).
    first_conv_normalization
        Hydra config for normalization after first conv.
        ``num_features`` is injected automatically.
        ``null`` to disable.
    first_conv_dropout
        Hydra config for dropout after first conv. ``null`` to disable.
    n_dil_layers
        Number of dilated convolutional layers.
    num_filters
        Number of filters in dilated layers.
    filter_size
        Kernel size in dilated layers.
    activation
        Hydra config for activation in dilated layers.
    normalization
        Hydra config for normalization in dilated layers (e.g., BatchNorm1d).
        ``null`` to disable. ``num_features`` is injected automatically.
    dropout
        Hydra config for dropout in dilated layers. ``null`` to disable.
    output_activation
        Hydra config for output activation.
    dense_bias
        Whether to add bias to the output linear layer.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        num_classes: int,
        target_names: list[str],
        output_length: int,
        first_conv_filters: int,
        first_conv_filter_size: int,
        first_conv_pool: dict | DictConfig | None,
        first_conv_activation: dict | DictConfig | None,
        first_conv_normalization: dict | DictConfig | None,
        first_conv_dropout: dict | DictConfig | None,
        n_dil_layers: int,
        num_filters: int,
        filter_size: int,
        activation: dict | DictConfig | None,
        normalization: dict | DictConfig | None,
        dropout: dict | DictConfig | None,
        output_activation: dict | DictConfig | None,
        dense_bias: bool,
    ):
        super().__init__()

        self._seq_len = seq_len
        self._num_classes = num_classes
        self._target_names = list(target_names) if not isinstance(target_names, list) else target_names
        self._output_length = output_length

        if self._output_length != 1:
            msg = (
                "DilatedCNN currently supports only output_length == 1, "
                f"but got output_length={self._output_length}. "
                "This model applies global average pooling over the sequence "
                "dimension, resulting in a single output bin. "
                "Either set output_length=1 for this architecture or use "
                "a model that implements multi-bin outputs."
            )
            logger.error(msg)
            raise ValueError(msg)

        self.num_input_channels = 4  # one-hot encoded DNA

        # ----- first convolutional block -----
        self.first_conv = nn.Conv1d(
            in_channels=self.num_input_channels,
            out_channels=first_conv_filters,
            kernel_size=first_conv_filter_size,
            stride=1,
            padding="same",
            bias=False,
        )

        self.first_bn = (
            hydra.utils.instantiate(first_conv_normalization, num_features=first_conv_filters)
            if first_conv_normalization is not None
            else None
        )

        # Activation
        self.first_activation = (
            hydra.utils.instantiate(first_conv_activation) if first_conv_activation is not None else None
        )

        # Pooling
        self.first_pool = hydra.utils.instantiate(first_conv_pool) if first_conv_pool is not None else None

        # Dropout
        self.first_dropout = hydra.utils.instantiate(first_conv_dropout) if first_conv_dropout is not None else None

        # ----- dilated convolutional layers -----
        self.dil_layers = nn.ModuleList()
        for i in range(1, n_dil_layers + 1):
            layer_dict = nn.ModuleDict()

            layer_dict["conv"] = nn.Conv1d(
                in_channels=first_conv_filters if i == 1 else num_filters,
                out_channels=num_filters,
                kernel_size=filter_size,
                stride=1,
                padding=0,
                bias=False,
                dilation=2**i,
            )

            if normalization is not None:
                layer_dict["bn"] = hydra.utils.instantiate(normalization, num_features=num_filters)

            if activation is not None:
                layer_dict["activation"] = hydra.utils.instantiate(activation)

            if dropout is not None:
                layer_dict["dropout"] = hydra.utils.instantiate(dropout)

            self.dil_layers.append(layer_dict)

        # ----- output head -----
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.output_linear = nn.Linear(num_filters, num_classes, bias=dense_bias)
        self.output_activation = hydra.utils.instantiate(output_activation) if output_activation is not None else None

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
        """DilatedCNN uses GAP pooling → scalar output per track, bin_size=1."""
        return 1

    @property
    def output_bins(self) -> int:
        return self._output_length

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x
            Integer-encoded sequence of shape ``(B, L)``, values in ``{0..3}``.

        Returns
        -------
        Predictions of shape ``(B, 1, num_classes)``.
        """
        # One-hot encode: (B, L) -> (B, L, 4)
        x = seq_indices_to_one_hot(x, -1)

        assert x.dim() == 3 and x.size(1) == self._seq_len, f"Expected shape (B, {self._seq_len}, 4), got {x.shape}"

        # (B, L, 4) -> (B, 4, L) for Conv1d
        x = x.transpose(1, 2)

        # First conv block
        x = self.first_conv(x)
        if self.first_bn is not None:
            x = self.first_bn(x)
        if self.first_activation is not None:
            x = self.first_activation(x)
        if self.first_pool is not None:
            x = self.first_pool(x)
        if self.first_dropout is not None:
            x = self.first_dropout(x)

        # Dilated conv layers with residual connections
        for layer_module in self.dil_layers:
            layer_dict = cast(nn.ModuleDict, layer_module)
            conv_x = layer_dict["conv"](x)

            if "bn" in layer_dict:
                conv_x = layer_dict["bn"](conv_x)

            if "activation" in layer_dict:
                conv_x = layer_dict["activation"](conv_x)

            # Symmetric crop for residual connection
            x_len = x.size(2)
            conv_x_len = conv_x.size(2)
            assert (x_len - conv_x_len) % 2 == 0, "Cropping amount is not even."
            crop = (x_len - conv_x_len) // 2
            x = x[:, :, crop : crop + conv_x_len]

            x = conv_x + x  # residual

            if "dropout" in layer_dict:
                x = layer_dict["dropout"](x)

        # GAP -> linear -> activation
        x = self.gap(x).squeeze(-1)  # (B, num_filters)
        x = self.output_linear(x)  # (B, num_classes)
        if self.output_activation is not None:
            x = self.output_activation(x)

        # Reshape to (B, 1, num_classes) for consistency with binned models
        x = x.unsqueeze(1)

        return x

    # ------------------------------------------------------------------
    # Checkpoint utilities
    # ------------------------------------------------------------------

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        map_location: str | None = None,
    ) -> "DilatedCNN":
        """
        Load model from a state_dict checkpoint (``.pt`` file).

        Parameters
        ----------
        checkpoint_path
            Path to checkpoint saved via ``torch.save(model.state_dict(), ...)``.
        map_location
            Device mapping (e.g. ``'cpu'``).

        Returns
        -------
        DilatedCNN with loaded weights, in eval mode.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        state = torch.load(str(checkpoint_path), map_location=map_location, weights_only=True)

        if isinstance(state, dict) and "model_config" in state:
            config = state["model_config"]
            weights = state["model_state_dict"]
        else:
            weights = state
            config = cls._infer_config_from_state_dict(weights)

        model = cls(**config)
        model.load_state_dict(weights, strict=True)
        model.eval()
        logger.info(f"Loaded DilatedCNN from {checkpoint_path}")
        return model

    @staticmethod
    def _infer_config_from_state_dict(state_dict: dict) -> dict:
        """Best-effort config inference from a bare state_dict."""
        first_conv_w = state_dict["first_conv.weight"]
        first_conv_filters = first_conv_w.shape[0]
        first_conv_filter_size = first_conv_w.shape[2]

        n_dil = 0
        while f"dil_layers.{n_dil}.conv.weight" in state_dict:
            n_dil += 1

        dil_w = state_dict[f"dil_layers.{n_dil - 1}.conv.weight"]
        num_filters = dil_w.shape[0]
        filter_size = dil_w.shape[2]

        out_w = state_dict["output_linear.weight"]
        num_classes = out_w.shape[0]

        has_bn = "dil_layers.0.bn.weight" in state_dict

        return {
            "seq_len": -1,  # caller must override
            "num_classes": num_classes,
            "target_names": [f"track_{i}" for i in range(num_classes)],
            "output_length": 1,
            "first_conv_filters": first_conv_filters,
            "first_conv_filter_size": first_conv_filter_size,
            "n_dil_layers": n_dil,
            "num_filters": num_filters,
            "filter_size": filter_size,
            "dense_bias": "output_linear.bias" in state_dict,
            "normalization": {"_target_": "torch.nn.BatchNorm1d", "momentum": 0.1, "eps": 1e-3} if has_bn else None,
            "activation": {"_target_": "torch.nn.ReLU"},
            "output_activation": {"_target_": "torch.nn.Softplus"},
            "first_conv_activation": {"_target_": "torch.nn.GELU"},
        }


def load_dilated_cnn_from_lightning_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | None = None,
) -> DilatedCNN:
    """
    Load DilatedCNN from a Lightning checkpoint (``.ckpt`` file).

    Parameters
    ----------
    checkpoint_path
        Path to the Lightning ``.ckpt`` file.
    map_location
        Device mapping (e.g. ``'cpu'``, ``'cuda:0'``).

    Returns
    -------
    DilatedCNN model with loaded weights, in eval mode.
    """
    from enhancerdesigner.models.lightning_module import BaseLightningModule

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info(f"Loading Lightning checkpoint: {checkpoint_path}")

    checkpoint = torch.load(str(checkpoint_path), map_location=map_location, weights_only=False)
    hyper_parameters = checkpoint.get("hyper_parameters", {})

    lightning_module = BaseLightningModule(**hyper_parameters)
    lightning_module.load_state_dict(checkpoint["state_dict"])

    model = lightning_module.model
    model.eval()

    logger.info("Loaded DilatedCNN from Lightning checkpoint")
    logger.info(f"  Model type: {type(model).__name__}")
    if hasattr(model, "target_names"):
        logger.info(f"  Tracks: {len(model.target_names)}")

    return model


def create_dilated_cnn(
    target_names: list[str] | dict[str, list[str]],
    species_list: list[str] | None = None,  # noqa: ARG001 — accepted for API parity with create_enformer
    **model_config,
) -> DilatedCNN:
    """
    Factory function to create a DilatedCNN from config kwargs.

    Infers ``num_classes`` from ``target_names`` so it doesn't
    need to be specified in the YAML config.

    Parameters
    ----------
    target_names
        Track names (list for single-species, dict for multi-species).
    species_list
        Ignored. Accepted for API parity with Enformer factory so that
        ``BaseLightningModule`` can call all factories uniformly.
    **model_config
        All other DilatedCNN constructor kwargs (from Hydra config).

    Returns
    -------
    Initialized DilatedCNN.
    """
    if isinstance(target_names, dict):
        num_classes = sum(len(v) for v in target_names.values())
        flat_names = [name for names in target_names.values() for name in names]
    else:
        num_classes = len(target_names)
        flat_names = target_names

    return DilatedCNN(
        num_classes=num_classes,
        target_names=flat_names,
        **model_config,
    )
