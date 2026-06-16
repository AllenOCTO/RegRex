"""PyTorch implementation of the ChromBPNet BPNet architecture.

ChromBPNet is a sequence-to-function model for predicting ATAC-seq/DNase-seq
accessibility profiles from DNA sequence. It uses a BPNet architecture with
dilated convolutions and two output heads: per-position profile logits and
scalar log-count predictions.

This module implements the sequence model (BPNet) without the bias model.
Weights can be loaded from pretrained Keras .h5 files produced by the
ChromBPNet training pipeline.

Reference: Pampari et al. (2023) https://www.nature.com/articles/s41588-023-01357-3
GitHub: https://github.com/kundajelab/chrombpnet
"""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

if TYPE_CHECKING:
    import h5py as h5py_type

logger = setup_logger(__name__)

# Default ChromBPNet architecture parameters from ENCODE / published models.
# All call sites should prefer config-provided or h5-inferred values.
CHROMBPNET_DEFAULT_FILTERS: int = 512
CHROMBPNET_DEFAULT_N_DIL_LAYERS: int = 8
CHROMBPNET_DEFAULT_INPUT_LENGTH: int = 2114
CHROMBPNET_DEFAULT_OUTPUT_LENGTH: int = 1000
CHROMBPNET_DEFAULT_FIRST_CONV_KERNEL_SIZE: int = 21
CHROMBPNET_DEFAULT_PROFILE_KERNEL_SIZE: int = 75


class ChromBPNetModel(BaseModel):
    """PyTorch implementation of the ChromBPNet BPNet architecture (without bias model).

    Implements the dilated BPNet sequence model used in ChromBPNet, which
    captures sequence-specific regulatory activity excluding sequencing bias.

    Architecture:
        - First Conv1d (kernel_size=21, valid padding, ReLU)
        - N dilated Conv1d layers (kernel_size=3, dilation=2^i, valid padding, ReLU,
          symmetric crop + residual addition)
        - Profile head: Conv1d (kernel_size=75, valid padding) → symmetric crop to
          ``output_length`` → ``(B, output_length, num_tasks)``
        - Counts head: GlobalAvgPool → Linear → ``(B, num_tasks)``

    ``forward()`` and ``forward_onehot()`` return profile logits
    ``(B, output_length, num_tasks)``.  For log-count predictions, call
    ``forward_counts()``.

    Weights from pretrained Keras ``.h5`` files can be loaded via
    :meth:`from_keras_h5`.

    Parameters
    ----------
    filters
        Number of convolutional filters throughout the network.
    n_dil_layers
        Number of dilated convolutional layers (dilation rates 2^1 .. 2^n).
    input_length
        Expected input sequence length in base pairs.
    output_length
        Number of output positions (base-resolution profile length).
    first_conv_kernel_size
        Kernel size of the first (non-dilated) convolutional layer.
    profile_kernel_size
        Kernel size of the profile output convolutional layer.
    target_names
        Names of output tracks. Typically a single-element list for ATAC/DNase.
    """

    def __init__(
        self,
        *,
        filters: int,
        n_dil_layers: int,
        input_length: int,
        output_length: int,
        first_conv_kernel_size: int = CHROMBPNET_DEFAULT_FIRST_CONV_KERNEL_SIZE,
        profile_kernel_size: int = CHROMBPNET_DEFAULT_PROFILE_KERNEL_SIZE,
        target_names: list[str],
    ):
        super().__init__()

        self._filters = filters
        self._n_dil_layers = n_dil_layers
        self._input_length = input_length
        self._output_length = output_length
        self._first_conv_kernel_size = first_conv_kernel_size
        self._profile_kernel_size = profile_kernel_size
        self._target_names = list(target_names)

        num_tasks = len(target_names)

        # First conv block (no dilation, valid padding)
        self.first_conv = nn.Conv1d(
            in_channels=4,
            out_channels=filters,
            kernel_size=first_conv_kernel_size,
            padding=0,
        )

        # Dilated conv layers (dilation rates 2^1, 2^2, ..., 2^n_dil_layers)
        self.dil_convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=filters,
                    out_channels=filters,
                    kernel_size=3,
                    padding=0,
                    dilation=2**i,
                )
                for i in range(1, n_dil_layers + 1)
            ]
        )

        # Profile head: large-kernel conv → crop
        self.profile_conv = nn.Conv1d(
            in_channels=filters,
            out_channels=num_tasks,
            kernel_size=profile_kernel_size,
            padding=0,
        )

        # Counts head: GAP → linear
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.count_dense = nn.Linear(filters, num_tasks)

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._input_length

    @property
    def bin_size(self) -> int:
        """ChromBPNet outputs base-resolution predictions; bin_size=1."""
        return 1

    @property
    def output_bins(self) -> int:
        return self._output_length

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """Named groups for selective freezing during finetuning.

        Returns:
            Dict mapping group names to module path patterns.
        """
        return {
            "backbone": ["first_conv", "dil_convs"],
            "conv_blocks": ["dil_convs"],
            "profile_head": ["profile_conv"],
            "counts_head": ["count_dense"],
        }

    # ------------------------------------------------------------------
    # Forward paths (BaseModel interface)
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on integer-encoded or one-hot input.

        Parameters
        ----------
        x
            Integer-encoded ``(B, L)`` with values in ``{0..4}``, or
            channels-last one-hot ``(B, L, 4)``, or channels-first one-hot
            ``(B, 4, L)`` (the format tangermeme attribution passes in).

        Returns
        -------
        Profile logits of shape ``(B, output_length, num_tasks)``.
        """
        if x.dim() == 2 and x.dtype in (torch.int32, torch.int64, torch.long):
            x = indices_to_onehot(x)  # (B, L) -> (B, L, 4)
        elif x.dim() == 3 and x.shape[1] == 4 and x.shape[2] != 4:
            # Channels-first one-hot from tangermeme (B, 4, L) -> (B, L, 4)
            x = x.permute(0, 2, 1)
        assert x.dim() == 3 and x.size(1) == self._input_length, (
            f"Expected shape (B, {self._input_length}, 4), got {x.shape}"
        )
        profile, _ = self._forward_channels_first(x.transpose(1, 2))
        return profile

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """Forward pass on one-hot input (design/generation path).

        Preserves gradient flow for gradient-based sequence design methods.

        Parameters
        ----------
        x
            One-hot sequence, channels-last: ``(B, input_length, 4)``.
        species
            Ignored; accepted for API compatibility with multi-species models.

        Returns
        -------
        Profile logits of shape ``(B, output_length, num_tasks)``.
        """
        profile, _ = self._forward_channels_first(x.transpose(1, 2))
        return profile

    # ------------------------------------------------------------------
    # ChromBPNet-specific extras
    # ------------------------------------------------------------------

    def forward_counts(self, x: torch.Tensor) -> torch.Tensor:
        """Return log-count predictions from one-hot input.

        Parameters
        ----------
        x
            One-hot sequence, channels-last: ``(B, input_length, 4)``.

        Returns
        -------
        Log-count predictions of shape ``(B, num_tasks)``.
        """
        _, counts = self._forward_channels_first(x.transpose(1, 2))
        return counts

    def forward_full(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return both profile logits and log-count predictions.

        Parameters
        ----------
        x
            One-hot sequence, channels-last: ``(B, input_length, 4)``.

        Returns
        -------
        profile
            Profile logits ``(B, output_length, num_tasks)``.
        counts
            Log-count predictions ``(B, num_tasks)``.
        """
        return self._forward_channels_first(x.transpose(1, 2))

    # ------------------------------------------------------------------
    # Internal computation
    # ------------------------------------------------------------------

    def _forward_channels_first(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared forward on channels-first input ``(B, 4, L)``.

        Returns
        -------
        profile
            Profile logits ``(B, output_length, num_tasks)``.
        counts
            Log-count predictions ``(B, num_tasks)``.
        """
        # First conv + ReLU (valid padding shrinks length by first_conv_kernel_size - 1)
        x = torch.relu(self.first_conv(x))

        # Dilated conv layers with residual connections
        for conv in self.dil_convs:
            conv_x = torch.relu(conv(x))

            # Symmetric crop x to match conv_x length before residual add
            x_len = x.size(2)
            conv_x_len = conv_x.size(2)
            assert (x_len - conv_x_len) % 2 == 0, f"Non-even symmetric crop: x_len={x_len}, conv_x_len={conv_x_len}"
            crop = (x_len - conv_x_len) // 2
            x = x[:, :, crop : crop + conv_x_len]
            x = conv_x + x  # residual add (no activation after add, matching original)

        # Counts head uses the final conv feature map before profile conv shrinks it
        counts = self.gap(x).squeeze(-1)  # (B, filters)
        counts = self.count_dense(counts)  # (B, num_tasks)

        # Profile head: large-kernel conv → symmetric crop to output_length
        prof = self.profile_conv(x)  # (B, num_tasks, L')
        prof_len = prof.size(2)
        assert prof_len >= self._output_length, (
            f"Profile conv output ({prof_len}) is shorter than output_length ({self._output_length}). "
            "Check input_length and architecture parameters."
        )
        cropsize = (prof_len - self._output_length) // 2
        assert (prof_len - self._output_length) % 2 == 0, (
            f"Cannot symmetrically crop profile from {prof_len} to {self._output_length}"
        )
        if cropsize > 0:
            prof = prof[:, :, cropsize : cropsize + self._output_length]

        # (B, num_tasks, output_length) -> (B, output_length, num_tasks)
        profile = prof.transpose(1, 2)

        return profile, counts

    # ------------------------------------------------------------------
    # Loading from model zoo or Keras h5
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "chrombpnet-H1ESC-ATAC-fold0",
        **kwargs,  # noqa: ARG003 — ignored; accepted for Hydra API parity (bin_size, input_length, …)
    ) -> "ChromBPNetModel":
        """Load a pretrained ChromBPNet model from the model zoo.

        Downloads and caches the model on first call; subsequent calls use
        the local cache.  See the Synapse download tutorial for setup
        instructions.

        Args:
            model_name: Model zoo entry name, e.g. ``"chrombpnet-H1ESC-ATAC-fold0"``.
            **kwargs: Ignored; accepted for Hydra API parity (``bin_size``,
                ``input_length``, ``output_bins``, …).

        Returns:
            :class:`ChromBPNetModel` loaded from the cached h5 file, in eval mode.

        Example:
            >>> model = ChromBPNetModel.from_pretrained("chrombpnet-H1ESC-ATAC-fold0")
            >>> model.input_length
            2114
        """
        from enhancerdesigner.models.model_zoo import load_model

        model = load_model(model_name)
        if not isinstance(model, ChromBPNetModel):
            logger.error("Expected ChromBPNetModel for %r, got %s", model_name, type(model).__name__)
            raise TypeError(f"Expected ChromBPNetModel for {model_name!r}, got {type(model).__name__}")
        return model

    @classmethod
    def from_keras_h5(
        cls,
        model_path: str | Path,
        target_names: list[str],
        *,
        nobias: bool = True,
    ) -> "ChromBPNetModel":
        """Load ChromBPNet weights from a Keras ``.h5`` model file.

        Supports models saved by the ChromBPNet training pipeline:

        - ``chrombpnet_model_nobias.h5``: BPNet without bias correction
          (layer prefix ``wo_bias_bpnet_``).  Use ``nobias=True``.
        - ``bias_model.h5`` or standalone bias BPNet: layer prefix ``bpnet_``.
          Use ``nobias=False``.

        Architecture parameters (filters, n_dil_layers, kernel sizes,
        input/output lengths) are inferred directly from the weight tensor
        shapes and model config stored in the h5 file.

        Args:
            model_path: Path to the Keras ``.h5`` file.
            target_names: Output track names (typically one element for ATAC/DNase).
            nobias: If ``True``, reads ``wo_bias_bpnet_`` prefixed layers.
                If ``False``, reads unprefixed ``bpnet_`` layers.

        Returns:
            ChromBPNetModel with weights loaded, in eval mode.

        Raises:
            ImportError: If ``h5py`` is not installed.
            FileNotFoundError: If ``model_path`` does not exist.
            ValueError: If the file is not a valid Keras ChromBPNet model.
        """
        try:
            import h5py
        except ImportError as e:
            msg = "h5py is required to load ChromBPNet Keras models. Install with: pip install h5py"
            logger.error(msg)
            raise ImportError(msg) from e

        model_path = Path(model_path)
        if not model_path.exists():
            msg = f"ChromBPNet model file not found: {model_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        logger.info("Loading ChromBPNet from Keras h5: %s", model_path)

        prefix = "wo_bias_bpnet" if nobias else "bpnet"
        prof_conv_layer = "wo_bias_bpnet_prof_out_precrop" if nobias else "prof_out_precrop"
        count_dense_layer = "wo_bias_bpnet_logcount_predictions" if nobias else "logcount_predictions"

        with h5py.File(model_path, "r") as f:
            weights = _read_keras_weights(f)
            input_length = _infer_input_length(f)

        # Validate expected layers are present
        first_conv_key = f"{prefix}_1st_conv"
        if first_conv_key not in weights:
            available = sorted(weights)
            msg = (
                f"Layer '{first_conv_key}' not found in {model_path}. "
                f"nobias={nobias}. Available layers with weights: {available}"
            )
            logger.error(msg)
            raise ValueError(msg)

        # Infer architecture from weight shapes
        first_conv_kernel = weights[first_conv_key]["kernel"]  # (kernel_size, 4, filters)
        first_conv_kernel_size: int = int(first_conv_kernel.shape[0])
        filters: int = int(first_conv_kernel.shape[2])

        # Count dilated layers by looking for {prefix}_1conv, {prefix}_2conv, ...
        n_dil_layers = 0
        while f"{prefix}_{n_dil_layers + 1}conv" in weights:
            n_dil_layers += 1

        if n_dil_layers == 0:
            msg = f"No dilated conv layers found with prefix '{prefix}_' in {model_path}"
            logger.error(msg)
            raise ValueError(msg)

        if prof_conv_layer not in weights:
            msg = f"Profile conv layer '{prof_conv_layer}' not found in {model_path}"
            logger.error(msg)
            raise ValueError(msg)

        profile_kernel = weights[prof_conv_layer]["kernel"]  # (kernel_size, filters, num_tasks)
        profile_kernel_size: int = int(profile_kernel.shape[0])

        output_length = _compute_output_length(input_length, first_conv_kernel_size, n_dil_layers, profile_kernel_size)

        logger.info(
            "Detected ChromBPNet params: filters=%d, n_dil_layers=%d, "
            "input_length=%d, output_length=%d, first_conv_ks=%d, profile_ks=%d",
            filters,
            n_dil_layers,
            input_length,
            output_length,
            first_conv_kernel_size,
            profile_kernel_size,
        )

        model = cls(
            filters=filters,
            n_dil_layers=n_dil_layers,
            input_length=input_length,
            output_length=output_length,
            first_conv_kernel_size=first_conv_kernel_size,
            profile_kernel_size=profile_kernel_size,
            target_names=target_names,
        )

        _load_conv1d_weights(model.first_conv, weights[first_conv_key])
        for i, conv in enumerate(model.dil_convs):
            # nn.ModuleList is non-generic in PyTorch stubs
            # so we can't statically verify conv is Conv1d, but we know it is by construction
            # this assert is for mypy's sake to allow type narrowing in _load_conv1d_weights
            assert isinstance(conv, nn.Conv1d)
            _load_conv1d_weights(conv, weights[f"{prefix}_{i + 1}conv"])
        _load_conv1d_weights(model.profile_conv, weights[prof_conv_layer])
        _load_linear_weights(model.count_dense, weights[count_dense_layer])

        model.eval()
        return model


# ---------------------------------------------------------------------------
# Factory for Hydra instantiation
# ---------------------------------------------------------------------------


def create_chrombpnet(
    target_names: list[str],
    species_list: list[str] | None = None,  # noqa: ARG001 — accepted for API parity
    **model_config,
) -> ChromBPNetModel:
    """Factory to create a ChromBPNetModel from Hydra config kwargs.

    Infers ``num_tasks`` from ``target_names`` so it does not need to appear
    in the YAML config.

    Args:
        target_names: Output track names.
        species_list: Ignored. Accepted for API parity with other model factories.
        **model_config: All other ChromBPNetModel constructor kwargs.

    Returns:
        Initialized ChromBPNetModel.
    """
    return ChromBPNetModel(target_names=target_names, **model_config)


# ---------------------------------------------------------------------------
# Keras h5 loading helpers
# ---------------------------------------------------------------------------


def _read_keras_weights(f: "h5py_type.File") -> dict[str, dict[str, np.ndarray]]:
    """Read all parameterized layer weights from a Keras h5 file (Keras 2 format).

    Args:
        f: Open h5py.File object.

    Returns:
        Dict mapping ``layer_name`` → ``{"kernel": ndarray, "bias": ndarray}``.
        Layers without weights (Cropping1D, Flatten, etc.) are omitted.
    """
    model_weights = f.get("model_weights")
    if model_weights is None:
        msg = "No 'model_weights' group found in h5 file. Is this a valid Keras model?"
        logger.error(msg)
        raise ValueError(msg)

    # Keras 2 stores layer names in an attribute on the model_weights group.
    layer_names_raw = model_weights.attrs.get("layer_names", [])
    layer_names: list[str] = [n.decode() if isinstance(n, bytes) else n for n in layer_names_raw]

    result: dict[str, dict[str, np.ndarray]] = {}

    for layer_name in layer_names:
        if layer_name not in model_weights:
            continue

        layer_group = model_weights[layer_name]

        # Keras 2 stores weight names in an attribute on the layer group.
        weight_names_raw = layer_group.attrs.get("weight_names", [])
        weight_names: list[str] = [n.decode() if isinstance(n, bytes) else n for n in weight_names_raw]

        if not weight_names:
            continue  # Skip layers without trainable weights

        params: dict[str, np.ndarray] = {}
        for weight_name in weight_names:
            # weight_name is like "layer_name/kernel:0" — navigate via h5py path
            data = np.array(layer_group[weight_name])
            # "layer_name/kernel:0" -> "kernel", "layer_name/bias:0" -> "bias"
            short = weight_name.split("/")[-1].split(":")[0]
            if short in ("kernel", "bias"):
                params[short] = data

        if params:
            result[layer_name] = params

    return result


def _infer_input_length(f: "h5py_type.File") -> int:
    """Read input sequence length from the Keras model config in an h5 file.

    Falls back to :data:`CHROMBPNET_DEFAULT_INPUT_LENGTH` if the config is
    absent or cannot be parsed.
    """
    import json

    model_config_raw = f.attrs.get("model_config")
    if model_config_raw is None:
        logger.warning("No model_config in h5 file; using default input_length=%d", CHROMBPNET_DEFAULT_INPUT_LENGTH)
        return CHROMBPNET_DEFAULT_INPUT_LENGTH

    model_config_str = model_config_raw.decode() if isinstance(model_config_raw, bytes) else model_config_raw

    try:
        config = json.loads(model_config_str)
        # Keras 2 Functional API: top-level config.layers[0] is the InputLayer
        layers = config["config"]["layers"]
        for layer in layers:
            cls_name = layer.get("class_name", "")
            if cls_name in ("InputLayer", "Input"):
                shape = layer["config"].get("batch_input_shape") or layer["config"].get("batch_shape")
                if shape and len(shape) >= 2 and shape[1] is not None:
                    return int(shape[1])
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        pass

    logger.warning("Could not parse input_length from model_config; using default %d", CHROMBPNET_DEFAULT_INPUT_LENGTH)
    return CHROMBPNET_DEFAULT_INPUT_LENGTH


def _compute_output_length(
    input_length: int,
    first_conv_kernel_size: int,
    n_dil_layers: int,
    profile_kernel_size: int,
) -> int:
    """Compute ChromBPNet output length from architecture parameters.

    Valid-padding convolutions reduce sequence length.  Each dilated layer i
    (dilation=2^i, kernel_size=3) reduces length by 2·2^i after symmetric
    cropping for the residual connection.

    Args:
        input_length: Input sequence length in bp.
        first_conv_kernel_size: Kernel size of the first convolutional layer.
        n_dil_layers: Number of dilated layers (dilation rates 2^1 .. 2^n).
        profile_kernel_size: Kernel size of the profile head convolutional layer.

    Returns:
        Output profile length in positions.
    """
    length = input_length - (first_conv_kernel_size - 1)
    for i in range(1, n_dil_layers + 1):
        length -= 2 * (2**i)  # symmetric crop reduction per dilated layer
    length -= profile_kernel_size - 1
    return length


def _load_conv1d_weights(conv: nn.Conv1d, keras_weights: dict[str, np.ndarray]) -> None:
    """Copy Keras Conv1D weights into a PyTorch Conv1d module.

    Keras Conv1D kernel shape: ``(kernel_size, in_channels, out_channels)``
    PyTorch Conv1d weight shape: ``(out_channels, in_channels, kernel_size)``
    """
    kernel = keras_weights["kernel"]  # (kernel_size, in_channels, out_channels)
    weight = np.transpose(kernel, (2, 1, 0))  # -> (out_channels, in_channels, kernel_size)
    conv.weight.data = torch.from_numpy(weight.copy()).float()

    if "bias" in keras_weights:
        conv.bias.data = torch.from_numpy(keras_weights["bias"].copy()).float()


def _load_linear_weights(linear: nn.Linear, keras_weights: dict[str, np.ndarray]) -> None:
    """Copy Keras Dense weights into a PyTorch Linear module.

    Keras Dense kernel shape: ``(in_features, out_features)``
    PyTorch Linear weight shape: ``(out_features, in_features)``
    """
    kernel = keras_weights["kernel"]  # (in_features, out_features)
    linear.weight.data = torch.from_numpy(kernel.T.copy()).float()

    if "bias" in keras_weights:
        linear.bias.data = torch.from_numpy(keras_weights["bias"].copy()).float()
