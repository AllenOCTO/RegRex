"""PyTorch implementation of a dilated CNN architecture for peak regression.

This is a PyTorch implementation of CREsted dilatedCNN model (Kempynck et al.,
CREsted, Zenodo 2024, doi:10.5281/zenodo.13320756).
The `conf/model/crested.yaml` preset configures this generic model with the
hyperparameters described for CREsted's `dilated_cnn` zoo architecture.

Note on regularization
----------------------
The published architecture applies a Keras L2 kernel regularizer (`l2(1e-5)`)
to each convolution kernel. Set `regularization.l2.kernels=1e-5` in training to add the identical
`1e-5 * sum(w^2)` term to the task loss. Keep optimizer `weight_decay=0`;
optimizer weight decay has different parameter scope and AdamW is decoupled from
the adaptive update.
"""

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import hydra
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from regrex.models.base import BaseModel, KernelGroup, ModelConstraints
from regrex.models.pooling import masked_mean
from regrex.utils.crop_geometry import center_crop_bounds
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import indices_to_onehot

logger = setup_logger(__name__)


class DilatedCNN(BaseModel):
    """
    Dilated CNN for sequence-to-function prediction.

    Uses exponentially increasing dilation rates with residual connections.
    All sub-modules (activations, normalization, dropout, pooling) are
    instantiated via Hydra `_target_` configs so nothing is hardcoded.

    Parameters
    ----------
    input_length
        Input sequence length in base pairs.
    num_classes
        Number of output tracks.
    target_names
        Names of the output tracks.
    output_bins
        Number of output bins. 1 for scalar (GAP) prediction.
    first_conv_filters
        Number of filters in the first convolutional layer.
    first_conv_filter_size
        Kernel size for the first convolutional layer.
    first_conv_pool
        Hydra config for pooling after the first conv (e.g., MaxPool1d).
        `null` to disable pooling.
    first_conv_activation
        Hydra config for activation after first conv
        (e.g., `{_target_: torch.nn.GELU}`).
    first_conv_normalization
        Hydra config for normalization after first conv.
        `num_features` is injected automatically.
        `null` to disable.
    first_conv_dropout
        Hydra config for dropout after first conv. `null` to disable.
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
        `null` to disable. `num_features` is injected automatically.
    dropout
        Hydra config for dropout in dilated layers. `null` to disable.
    output_activation
        Hydra config for output activation.
    dense_bias
        Whether to add bias to the output linear layer.
    weight_init
        Weight initialization scheme for conv/linear kernels. `None` (default)
        keeps PyTorch defaults; `"he_normal"` applies `kaiming_normal_`
        (fan-in, ReLU gain) with zeroed biases — the PyTorch equivalent of the
        Keras `he_normal` initializer named in CREsted's published
        `dilated_cnn` description.
    """

    # Global average pooling: one output bin at 1 bp per bin. The minimum input length
    # depends on the configured layers; see geometry_constraints and min_input_length.
    constraints = ModelConstraints("scalar", bin_size=1)

    @classmethod
    def geometry_constraints(cls, config: Mapping[str, Any]) -> ModelConstraints:
        """Return the class constraints plus the receptive-field minimum of *config*'s layers."""
        n_layers, filter_size = config.get("n_dil_layers"), config.get("filter_size")
        if not (isinstance(n_layers, int) and isinstance(filter_size, int)):
            return cls.constraints
        reduction = (filter_size - 1) * sum(2**i for i in range(1, n_layers + 1))
        minimum = _input_length_for(reduction, config.get("first_conv_pool"))
        return dataclasses.replace(cls.constraints, min_input_length=minimum)

    def __init__(
        self,
        *,
        input_length: int,
        num_classes: int,
        target_names: list[str],
        output_bins: int,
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
        weight_init: str | None = None,
    ):
        super().__init__()

        self._input_length = input_length
        self._num_classes = num_classes
        self._target_names = list(target_names) if not isinstance(target_names, list) else target_names
        self._output_bins = output_bins

        if self._output_bins != 1:
            msg = (
                "DilatedCNN currently supports only output_bins == 1, "
                f"but got output_bins={self._output_bins}. "
                "This model applies global average pooling over the sequence "
                "dimension, resulting in a single output bin. "
                "Either set output_bins=1 for this architecture or use "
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

        self._apply_weight_init(weight_init)

    def _apply_weight_init(self, weight_init: str | None) -> None:
        """Initialize conv/linear kernels according to `weight_init`.

        `None` leaves PyTorch defaults untouched. `"he_normal"` applies
        `kaiming_normal_` (fan-in, ReLU gain) and zeroes biases, matching
        Keras `he_normal`.
        """
        if weight_init is None:
            return
        if weight_init != "he_normal":
            msg = f'Unsupported weight_init "{weight_init}". Supported: None, "he_normal".'
            logger.error(msg)
            raise ValueError(msg)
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
        return self._input_length

    @property
    def bin_size(self) -> int:
        """DilatedCNN uses GAP pooling → scalar output per track, bin_size=1."""
        return 1

    @property
    def min_input_length(self) -> int:
        """Smallest input length in bp this model's first pool and unpadded dilated convolutions accept."""
        reduction = 0
        for layer in self.dil_layers:
            conv = cast(nn.Conv1d, cast(nn.ModuleDict, layer)["conv"])
            reduction += (conv.kernel_size[0] - 1) * conv.dilation[0]
        pool = None
        if isinstance(self.first_pool, nn.MaxPool1d | nn.AvgPool1d):
            pool = {
                "_target_": f"torch.nn.{type(self.first_pool).__name__}",
                **{
                    key: value[0] if isinstance(value, tuple) else value
                    for key in ("kernel_size", "stride", "padding", "dilation", "ceil_mode")
                    if (value := getattr(self.first_pool, key, None)) is not None
                },
            }
        elif self.first_pool is not None:
            return super().min_input_length
        minimum = _input_length_for(reduction, pool)
        return super().min_input_length if minimum is None else minimum

    @property
    def output_bins(self) -> int:
        return self._output_bins

    @property
    def consumes_content_mask(self) -> bool:
        """DilatedCNN excludes fill positions from its global average pool.

        When a `content_mask` reaches `forward()` / `forward_onehot()` the GAP
        uses `masked_mean()` over real positions only; when it
        is `None` the pool is the plain unmasked mean (unchanged behaviour).
        """
        return True

    @property
    def regularization_groups(self) -> Mapping[str, tuple[KernelGroup, ...]]:
        """Declare stem and dilated convolution kernels, excluding the dense readout."""
        return {"kernels": (KernelGroup(("first_conv", "dil_layers"), module_types=(nn.Conv1d,)),)}

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Named groups for selective freezing during finetuning.

        Returns:
            Dict mapping group names to module path patterns for DilatedCNN:
            - "backbone": Early convolutional stack (`first_conv`, `dil_layers`)
            - "conv_blocks": Individual dilated convolutional blocks (`dil_layers`)
            - "head": Output head layers (`output_linear`)
        """
        return {
            "backbone": ["first_conv", "dil_layers"],
            "conv_blocks": ["dil_layers"],
            "head": ["output_linear"],
        }

    # ------------------------------------------------------------------
    # Pretrained loading
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        filename: str = "model.ckpt",
        map_location: str | None = None,
    ) -> "DilatedCNN":
        """
        Load a pretrained DilatedCNN from HuggingFace Hub.

        Downloads the Lightning checkpoint (`filename`) from the given Hub
        repository and returns the extracted `DilatedCNN` model.

        Args:
            repo_id: HuggingFace repository ID (e.g. `"your-org/dilated-cnn-human"`).
            filename: Checkpoint filename inside the repository (default: `"model.ckpt"`).
            map_location: Device to load the checkpoint onto (e.g. `"cpu"`, `"cuda:0"`).
                          If `None`, loads to the same device as when saved.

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

    def forward_onehot(
        self,
        x: torch.Tensor,
        species: str | None = None,
        content_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass on one-hot input (design/generation path).

        Transposes `(B, L, 4)` → `(B, 4, L)` and feeds the one-hot
        tensor directly into the convolutional stack, preserving gradient
        flow for Ledidi and other gradient-based design methods.

        Parameters
        ----------
        x
            One-hot sequence, channels-last: `(B, input_length, 4)`.
        species
            Ignored.  Accepted for API compatibility with multi-species models.
        content_mask
            Optional bp-resolution content mask `(B, L)`, `True` = real content.
            When provided, the GAP averages over real positions only (fill excluded);
            when `None` the GAP is the plain unmasked mean (unchanged behaviour).

        Returns
        -------
        Predictions: `(B, 1, num_classes)`.
        """
        return self._forward_onehot(x.transpose(1, 2), content_mask=content_mask)

    def forward(self, x: torch.Tensor, content_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x
            Integer-encoded sequence of shape `(B, L)`, values in `{0..3}`.
        content_mask
            Optional bp-resolution content mask `(B, L)`, `True` = real content.
            When provided, the GAP averages over real positions only (fill excluded);
            when `None` the GAP is the plain unmasked mean (unchanged behaviour).

        Returns
        -------
        Predictions of shape `(B, 1, num_classes)`.
        """
        # One-hot encode using the project's canonical encoding function
        x = indices_to_onehot(x)  # (B, L) -> (B, L, 4)

        assert x.dim() == 3 and x.size(1) == self._input_length, (
            f"Expected shape (B, {self._input_length}, 4), got {x.shape}"
        )

        # (B, L, 4) -> (B, 4, L) for Conv1d
        x = x.transpose(1, 2)

        return self._forward_onehot(x, content_mask=content_mask)

    def _forward_onehot(self, x: torch.Tensor, content_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Shared conv stack on channels-first one-hot input `(B, 4, L)`.

        Both `forward` (integer path) and `forward_onehot` (one-hot
        path) delegate here after converting to `(B, 4, L)`.

        When `content_mask` is given it is downsampled with the geometry of `first_pool`
        (see `_pool_mask()`) and the symmetric residual crops the features undergo, so it
        stays length-aligned at the GAP, where `masked_mean()` keeps fill out of the
        average. This preserves *alignment*, not exact masked-pooling semantics: a pool
        window straddling the content/fill boundary can fold fill-derived activations
        into a bin the mask marks valid (as `first_conv`'s receptive field already
        does). It is an accepted boundary approximation whose goal is to stop the GAP
        denominator being diluted by fill; exact mask-aware pooling (`pool(x*m)/pool(m)`)
        is deferred.
        """
        # Track the content mask as a float (B, 1, L) so it can broadcast across
        # channels and follow the features' spatial reductions (pool + crops).
        mask: torch.Tensor | None = None
        if content_mask is not None:
            if content_mask.shape != (x.size(0), x.size(2)):
                msg = f"Expected content_mask (B={x.size(0)}, L={x.size(2)}), got {tuple(content_mask.shape)}"
                logger.error(msg)
                raise ValueError(msg)
            # Pooling the mask with first_pool's geometry (below) only downsamples correctly
            # if the pool is parameter-free (MaxPool/AvgPool); a parameterized pool would
            # apply learned weights to a 0/1 mask and silently corrupt it. Even parameter-free,
            # a padded AvgPool1d (count_include_pad=True) softens the mask to fractional
            # edge values rather than a clean 0/1 -- an accepted approximation, not exact.
            if self.first_pool is not None and any(p.numel() for p in self.first_pool.parameters()):
                msg = "content_mask requires a parameter-free first_pool; got a parameterized pool"
                logger.error(msg)
                raise ValueError(msg)
            # Match x's device and dtype: the mask may arrive on CPU while x is on GPU.
            mask = content_mask.unsqueeze(1).to(device=x.device, dtype=x.dtype)  # (B, 1, L)
            has_content = (mask > 0).any(dim=2).squeeze(1)  # (B,), before the pool and crops

        # First conv block
        x = self.first_conv(x)
        if self.first_bn is not None:
            x = self.first_bn(x)
        if self.first_activation is not None:
            x = self.first_activation(x)
        if self.first_pool is not None:
            x = self.first_pool(x)
            if mask is not None:
                mask = _pool_mask(self.first_pool, mask)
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

            # Symmetric crop for residual connection. The receptive field grows by the same
            # amount on both sides, so the difference must be even; the centre crop is then
            # exactly symmetric.
            x_len = x.size(2)
            conv_x_len = conv_x.size(2)
            assert (x_len - conv_x_len) % 2 == 0, "Cropping amount is not even."
            crop, crop_end = center_crop_bounds(x_len, conv_x_len)
            x = x.narrow(2, crop, crop_end - crop)
            if mask is not None:
                mask = mask.narrow(2, crop, crop_end - crop)

            x = conv_x + x  # residual

            if "dropout" in layer_dict:
                x = layer_dict["dropout"](x)

        # GAP -> linear -> activation. With a content mask, average over real
        # positions only (de-diluted); otherwise the plain unmasked mean.
        if mask is not None:
            # A row whose content lies entirely in the receptive-field margin cropped above
            # would be pooled over nothing and predicted from the bias alone, while the
            # support mask (a fact about the data) still supervises it. Refuse such rows.
            # An all-fill row has nothing to see and is excluded downstream, so it passes.
            hidden = has_content & ~(mask.squeeze(1) > 0).any(dim=1)
            if hidden.any():
                rows = torch.nonzero(hidden).flatten().tolist()
                msg = (
                    f"Rows {rows} have content only in the receptive-field margin that DilatedCNN "
                    "crops before pooling, so their prediction cannot depend on it. Trim the fill so "
                    "the content reaches the pooled region, or drop these rows."
                )
                logger.error(msg)
                raise ValueError(msg)
            x = masked_mean(x, mask, dim=2)  # (B, num_filters)
        else:
            x = self.gap(x).squeeze(-1)  # (B, num_filters)
        x = self.output_linear(x)  # (B, num_classes)
        if self.output_activation is not None:
            x = self.output_activation(x)

        # Reshape to (B, 1, num_classes) for consistency with binned models
        x = x.unsqueeze(1)

        return x


def load_dilated_cnn_from_lightning_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | None = None,
) -> DilatedCNN:
    """
    Load DilatedCNN from a Lightning checkpoint (`.ckpt` file).

    Parameters
    ----------
    checkpoint_path
        Path to the Lightning `.ckpt` file.
    map_location
        Device mapping (e.g. `'cpu'`, `'cuda:0'`).

    Returns
    -------
    DilatedCNN model with loaded weights, in eval mode.
    """
    from regrex.models.lightning_module import BaseLightningModule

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


def _pool_mask(pool: nn.Module, mask: torch.Tensor) -> torch.Tensor:
    """Downsample a ``(B, 1, L)`` content mask with the geometry of ``pool``, without calling it.

    The mask must shrink exactly as the features do, but it must not pass through the pool
    *module*: attribution hooks on that module (tangermeme's DeepLIFT rescale rule for
    ``MaxPool1d``) record each call's input and output, and a second call with the
    single-channel mask would overwrite the feature activations and break the backward
    pass. ``MaxPool1d`` and ``AvgPool1d`` use their functional forms; an ``nn.Sequential``
    is walked child by child; any other parameter-free leaf pool runs its ``forward``
    directly, which bypasses module hooks. A composite of another kind is refused, because
    its ``forward`` would call its children and so their hooks.
    """
    with torch.no_grad():
        if isinstance(pool, nn.MaxPool1d):
            return F.max_pool1d(mask, pool.kernel_size, pool.stride, pool.padding, pool.dilation, pool.ceil_mode)
        if isinstance(pool, nn.AvgPool1d):
            return F.avg_pool1d(
                mask, pool.kernel_size, pool.stride, pool.padding, pool.ceil_mode, pool.count_include_pad
            )
        if isinstance(pool, nn.Sequential):
            for child in pool:
                mask = _pool_mask(child, mask)
            return mask
        if next(pool.children(), None) is not None:
            msg = (
                f"content_mask needs a first_pool that is MaxPool1d, AvgPool1d, a parameter-free leaf pool, or an "
                f"nn.Sequential of those; got {type(pool).__name__} with child modules, whose forward hooks would "
                "see the mask. Use one of those pools, or run without a content_mask."
            )
            logger.error(msg)
            raise TypeError(msg)
        return cast(torch.Tensor, pool.forward(mask))


_POOLS = {f"torch.nn.{name}" for name in ("MaxPool1d", "AvgPool1d")} | {
    f"torch.nn.modules.pooling.{name}" for name in ("MaxPool1d", "AvgPool1d")
}


def _input_length_for(reduction: int, first_conv_pool: Mapping[str, Any] | None) -> int | None:
    """Return the smallest input length leaving one position after the dilated convolutions.

    *reduction* is the total length the unpadded dilated convolutions remove; the first
    convolution keeps the length (`padding="same"`). A first pool is inverted when it is a
    `MaxPool1d` or `AvgPool1d` with `ceil_mode` off; any other pool gives `None`
    (no declared minimum).
    """
    needed = reduction + 1
    if first_conv_pool is None:
        return needed
    pool = dict(first_conv_pool)
    kernel = pool.get("kernel_size")
    stride = pool.get("stride") or kernel
    padding, dilation = pool.get("padding", 0), pool.get("dilation", 1)
    if (
        pool.get("_target_") not in _POOLS
        or pool.get("ceil_mode", False)
        or not all(isinstance(value, int) for value in (kernel, stride, padding, dilation))
    ):
        return None
    # Pool output length is floor((L + 2p - d(k-1) - 1) / s) + 1; invert it for `needed` outputs.
    return max(1, (needed - 1) * stride + dilation * (kernel - 1) + 1 - 2 * padding)


def create_dilated_cnn(
    target_names: list[str] | dict[str, list[str]],
    species_list: list[str] | None = None,  # noqa: ARG001 — accepted for API parity with create_enformer
    **model_config,
) -> DilatedCNN:
    """
    Factory function to create a DilatedCNN from config kwargs.

    Infers `num_classes` from `target_names` so it doesn't
    need to be specified in the YAML config.

    Parameters
    ----------
    target_names
        Track names (list for single-species, dict for multi-species).
    species_list
        Ignored. Accepted for API parity with Enformer factory so that
        `BaseLightningModule` can call all factories uniformly.
    **model_config
        All other DilatedCNN constructor kwargs (from Hydra config).

    Returns
    -------
    Initialized DilatedCNN.
    """
    if isinstance(target_names, dict):
        msg = (
            "DilatedCNN does not support multi-species target_names (dict). "
            "Pass a flat list of track names instead. "
            "Multi-species CNN support is planned in the future."
        )
        logger.error(msg)
        raise NotImplementedError(msg)

    return DilatedCNN(
        num_classes=len(target_names),
        target_names=target_names,
        **model_config,
    )
