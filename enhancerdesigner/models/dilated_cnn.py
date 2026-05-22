"""PyTorch implementation of dilated CNN architecture for peak regression.

Note on Keras weight porting
----------------------------
The original Keras implementation uses ``kernel_regularizer=l2(1e-5)`` on Conv1D layers.
The PyTorch equivalent is ``weight_decay`` in the optimizer.
To match Keras exactly, set ``optimizer.weight_decay: 1e-5`` in ``conf/optimizer/*.yaml``.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

logger = setup_logger(__name__)


class DilatedCNN(BaseModel):
    """
    Dilated CNN for sequence-to-function prediction.

    Uses exponentially increasing dilation rates with residual connections.
    All sub-modules (activations, normalization, dropout, pooling) are
    instantiated via Hydra ``_target_`` configs so nothing is hardcoded.

    Supports both single-species (one output head) and multi-species
    (per-species output heads sharing the CNN backbone) modes.

    Parameters
    ----------
    seq_len
        Input sequence length in base pairs.
    num_classes
        Number of output tracks. Deprecated — prefer ``output_heads``.
    target_names
        Names of the output tracks (list for single-species, dict for multi-species).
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
    output_heads
        Mapping from head name to number of output tracks.
        For single-species, ``{"head": num_classes}``.
        For multi-species, ``{species: num_tracks, ...}``.
        If not provided, inferred from ``num_classes``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        num_classes: int,
        target_names: list[str] | dict[str, list[str]],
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
        output_heads: dict[str, int] | None = None,
    ):
        super().__init__()

        self._seq_len = seq_len
        self._num_classes = num_classes
        self._target_names: list[str] | dict[str, list[str]] = (
            target_names if isinstance(target_names, dict) else list(target_names)
        )
        self._output_length = output_length

        # Determine output heads
        if output_heads is not None:
            self._output_heads = output_heads
        else:
            self._output_heads = {"head": num_classes}
        self.is_single_head = len(self._output_heads) == 1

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

        # ----- output head(s) -----
        self.gap = nn.AdaptiveAvgPool1d(1)
        self._heads = nn.ModuleDict(
            {name: nn.Linear(num_filters, n_tracks, bias=dense_bias) for name, n_tracks in self._output_heads.items()}
        )
        self.output_activation = hydra.utils.instantiate(output_activation) if output_activation is not None else None

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Names of output tracks (list or per-species dict)."""
        return self._target_names

    @target_names.setter
    def target_names(self, value: list[str] | dict[str, list[str]]) -> None:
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

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Named groups for selective freezing during finetuning.

        Returns:
            Dict mapping group names to module path patterns for DilatedCNN:
            - "backbone": Early convolutional stack (``first_conv``, ``dil_layers``)
            - "conv_blocks": Individual dilated convolutional blocks (``dil_layers``)
            - "head": Output head layers (``_heads``)
        """
        return {
            "backbone": ["first_conv", "dil_layers"],
            "conv_blocks": ["dil_layers"],
            "head": ["_heads"],
        }

    # ------------------------------------------------------------------
    # Pretrained loading
    # ------------------------------------------------------------------

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, **kwargs) -> None:  # type: ignore[override]
        """Load state dict with backward compatibility for old checkpoints.

        Migrates ``output_linear.*`` keys to ``_heads.head.*`` so that
        checkpoints saved before the multi-head refactor still load.
        """
        migrated = {}
        for key, value in state_dict.items():
            if key.startswith("output_linear."):
                new_key = key.replace("output_linear.", "_heads.head.", 1)
                logger.debug("Migrating state_dict key: %s -> %s", key, new_key)
                migrated[new_key] = value
            else:
                migrated[key] = value
        super().load_state_dict(migrated, strict=strict, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        filename: str = "model.ckpt",
        map_location: str | None = None,
    ) -> "DilatedCNN":
        """
        Load a pretrained DilatedCNN from HuggingFace Hub.

        Downloads the Lightning checkpoint (``filename``) from the given Hub
        repository and returns the extracted :class:`DilatedCNN` model.

        Args:
            repo_id: HuggingFace repository ID (e.g. ``"your-org/dilated-cnn-human"``).
            filename: Checkpoint filename inside the repository (default: ``"model.ckpt"``).
            map_location: Device to load the checkpoint onto (e.g. ``"cpu"``, ``"cuda:0"``).
                          If ``None``, loads to the same device as when saved.

        Returns:
            DilatedCNN model with loaded weights, in eval mode.

        Example:
            >>> model = DilatedCNN.from_pretrained("your-org/dilated-cnn-human")
            >>> model.eval()
        """
        from huggingface_hub import hf_hub_download

        logger.info(f"Downloading DilatedCNN checkpoint from HuggingFace Hub: {repo_id}/{filename}")
        local_path = hf_hub_download(repo_id=repo_id, filename=filename)
        logger.info(f"Downloaded to: {local_path}")
        return load_dilated_cnn_from_lightning_checkpoint(local_path, map_location=map_location)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor | dict[str, torch.Tensor]:  # type: ignore[override]
        """
        Forward pass on one-hot input (design/generation path).

        Transposes ``(B, L, 4)`` → ``(B, 4, L)`` and feeds the one-hot
        tensor directly into the convolutional stack, preserving gradient
        flow for Ledidi and other gradient-based design methods.

        Parameters
        ----------
        x
            One-hot sequence, channels-last: ``(B, input_length, 4)``.
        species
            For multi-species models, which species head to return.
            If None, returns all heads as a dict (multi-head) or tensor (single-head).

        Returns
        -------
        Single-head: ``(B, 1, num_classes)``.
        Multi-head with species: ``(B, 1, num_tracks)``.
        Multi-head without species: ``dict[str, (B, 1, num_tracks)]``.
        """
        out = self._forward_onehot(x.transpose(1, 2))

        if self.is_single_head:
            return next(iter(out.values()))

        # Multi-head
        if species is not None:
            if species not in self._output_heads:
                msg = f"Species '{species}' not in model outputs. Available: {list(self._output_heads.keys())}"
                logger.error(msg)
                raise ValueError(msg)
            return out[species]

        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:  # type: ignore[override]
        """
        Forward pass.

        Parameters
        ----------
        x
            Integer-encoded sequence of shape ``(B, L)``, values in ``{0..3}``.

        Returns
        -------
        Single-head: tensor of shape ``(B, 1, num_classes)``.
        Multi-head: ``dict[str, (B, 1, num_tracks)]`` keyed by species.
        """
        # One-hot encode using the project's canonical encoding function
        x = indices_to_onehot(x)  # (B, L) -> (B, L, 4)

        assert x.dim() == 3 and x.size(1) == self._seq_len, f"Expected shape (B, {self._seq_len}, 4), got {x.shape}"

        # (B, L, 4) -> (B, 4, L) for Conv1d
        x = x.transpose(1, 2)

        out = self._forward_onehot(x)

        if self.is_single_head:
            return next(iter(out.values()))

        return out

    def _forward_onehot(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Shared conv stack on channels-first one-hot input ``(B, 4, L)``.

        Both ``forward`` (integer path) and ``forward_onehot`` (one-hot
        path) delegate here after converting to ``(B, 4, L)``.

        Returns:
            Dict mapping head name to output tensor ``(B, 1, num_tracks)``.
        """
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

        # GAP -> per-head linear -> activation
        x = self.gap(x).squeeze(-1)  # (B, num_filters)

        outputs: dict[str, torch.Tensor] = {}
        for name, head in self._heads.items():
            h = head(x)  # (B, num_tracks)
            if self.output_activation is not None:
                h = self.output_activation(h)
            h = h.unsqueeze(1)  # (B, 1, num_tracks)
            outputs[name] = h

        return outputs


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
        logger.info(f"  Tracks: {len(cast(list, model.target_names))}")

    return cast("DilatedCNN", model)


def create_dilated_cnn(
    target_names: list[str] | dict[str, list[str]],
    species_list: list[str] | None = None,  # noqa: ARG001 — accepted for API parity with create_enformer
    **model_config,
) -> DilatedCNN:
    """
    Factory function to create a DilatedCNN from config kwargs.

    Infers ``output_heads`` from ``target_names`` so it doesn't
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
        output_heads = {species: len(tracks) for species, tracks in target_names.items()}
        # num_classes is the total across all heads (for backward compat parameter)
        num_classes = sum(output_heads.values())
    else:
        output_heads = {"head": len(target_names)}
        num_classes = len(target_names)

    return DilatedCNN(
        num_classes=num_classes,
        target_names=target_names,
        output_heads=output_heads,
        **model_config,
    )
