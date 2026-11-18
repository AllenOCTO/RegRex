"""Borzoi wrapper.

Set ``kernel_l2=2e-8`` and ``transformer_kernel_l2=1e-8`` to enable the
published kernel penalties during training. Both default to zero. Keep
optimizer weight decay at zero; it differs in parameter scope and clipping order.
"""

import importlib.util
import math
from pathlib import Path

import torch
import torch.nn as nn
from borzoi_pytorch import Borzoi

from regrex.models.base import BaseModel, ModelConstraints
from regrex.models.enformer import load_pretrained_target_names
from regrex.models.output_crop import ExactOutputCrop
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

# Canonical architecture specs for the published Borzoi model.
# Used as defaults when configs don't specify values explicitly.
# All call sites should prefer config-provided values over these.
BORZOI_DEFAULT_INPUT_LENGTH: int = 524_288
BORZOI_DEFAULT_BIN_SIZE: int = 32
# Published Borzoi scores the central 196,608 bp = 6,144 bins (32 bp/bin); 16,384 bins is the full 524,288/32 grid.
BORZOI_DEFAULT_OUTPUT_BINS: int = 6_144
BORZOI_DEFAULT_DIM: int = 1536  # This is the default model dimension used in the original Borzoi architecture


def _set_output_crop(borzoi: Borzoi, output_bins: int) -> None:
    """Make *borzoi* return exactly ``output_bins`` bins, in place of its upstream crop.

    The upstream ``TargetLengthCrop`` trims both ends equally and so returns one bin fewer
    than requested for an odd difference (and none for one bin from an even count).
    ``Borzoi.forward`` and ``Borzoi.predict`` read ``self.crop`` / ``self.crop.target_length``,
    which :class:`~regrex.models.output_crop.ExactOutputCrop` provides.
    """
    from borzoi_pytorch.pytorch_borzoi_utils import TargetLengthCrop

    if not isinstance(borzoi.crop, TargetLengthCrop | ExactOutputCrop):
        msg = (
            f"Expected the upstream Borzoi crop at model.crop, found {type(borzoi.crop).__name__}; "
            "the installed borzoi-pytorch layout changed."
        )
        logger.error(msg)
        raise TypeError(msg)
    borzoi.crop = ExactOutputCrop(output_bins)


class BorzoiWrapper(BaseModel):
    """
    Borzoi wrapper that provides a consistent interface for both
    single-species and multi-species training modes.

    Inherits from :class:`BaseModel` to satisfy the common model API.
    """

    # Crop rule: output_bins <= input_length // bin_size.
    constraints = ModelConstraints("profile")

    def __init__(
        self,
        output_heads: dict[str, int],
        depth: int = 8,
        heads: int = 8,
        dropout_rate: float = 0.2,
        attn_dropout: float = 0.05,
        pos_dropout: float = 0.01,
        use_checkpointing: bool = False,
        input_length: int = BORZOI_DEFAULT_INPUT_LENGTH,
        bin_size: int = BORZOI_DEFAULT_BIN_SIZE,
        output_bins: int = BORZOI_DEFAULT_OUTPUT_BINS,
        dim: int = BORZOI_DEFAULT_DIM,
        use_flash_attention: bool = False,
        kernel_l2: float = 0.0,
        transformer_kernel_l2: float = 0.0,
        **borzoi_kwargs,
    ):
        """Initialize Borzoi wrapper.

        Args:
            output_heads: Mapping from species name to number of output tracks.
            depth: Number of transformer layers.
            heads: Number of attention heads.
            dropout_rate: Dropout probability.
            attn_dropout: Attention-specific dropout probability.
            pos_dropout: Positional encoding dropout probability.
            use_checkpointing: Enable gradient checkpointing to save memory.
            input_length: Input sequence length in base pairs.
            bin_size: Base pairs per output bin.
            output_bins: Number of output bins.
            dim: Model hidden dimension.
            use_flash_attention: Use flash-attention kernels (``flashzoi``) instead of
                standard attention. Requires the optional ``flash-attn`` package
                (run ``uv sync`` first, then ``uv sync --group flash-attn``); falls
                back to standard attention with a warning if it is not installed.
            kernel_l2: L2 coefficient for convolution/projection and species-head kernels.
                Active heads are averaged to match the equally weighted species losses.
            transformer_kernel_l2: L2 coefficient for transformer linear kernels.
            **borzoi_kwargs: Extra kwargs forwarded to ``Borzoi.from_hparams``.
        """
        super().__init__()

        if any(not math.isfinite(value) or value < 0 for value in (kernel_l2, transformer_kernel_l2)):
            msg = "kernel_l2 and transformer_kernel_l2 must be finite and non-negative."
            logger.error(msg)
            raise ValueError(msg)
        self.kernel_l2 = kernel_l2
        self.transformer_kernel_l2 = transformer_kernel_l2

        if use_flash_attention:
            if importlib.util.find_spec("flash_attn") is None:
                logger.warning(
                    "use_flash_attention=True but flash-attn is not installed; "
                    "falling back to standard attention. Run `uv sync` first, then "
                    "`uv sync --group flash-attn`."
                )
            else:
                try:
                    import flash_attn  # noqa: F401
                except (ImportError, OSError) as exc:
                    logger.warning(
                        "use_flash_attention=True but flash-attn could not be imported (%s); "
                        "falling back to standard attention. Run `uv sync` first, then "
                        "`uv sync --group flash-attn`.",
                        exc,
                    )
                else:
                    borzoi_kwargs["flashed"] = True

        self.output_heads = output_heads
        self.is_single_head = len(output_heads) == 1
        self._target_names: dict[str, list[str]] | list[str] = []  # set via target_names setter

        self._input_length = input_length
        self._bin_size = bin_size
        self._output_bins = output_bins
        self.constraints.check(
            input_length=input_length, bin_size=bin_size, output_bins=output_bins, subject="BorzoiWrapper"
        )

        # Enable mouse head if it's in output_heads
        enable_mouse_head = "mouse" in output_heads

        # Pass bins_to_return to configure output dimensions
        logger.info(f"Creating Borzoi with dim={dim}, output_bins={self._output_bins}, bin_size={self._bin_size}")

        self.model = Borzoi.from_hparams(
            dim=dim,
            depth=depth,
            heads=heads,
            output_heads=output_heads,
            dropout_rate=dropout_rate,
            attn_dropout=attn_dropout,
            pos_dropout=pos_dropout,
            enable_mouse_head=enable_mouse_head,
            use_checkpointing=use_checkpointing,
            bins_to_return=self._output_bins,  # This configures the output dimensions
            **borzoi_kwargs,
        )
        _set_output_crop(self.model, self._output_bins)

    def regularization_loss(self, *, species: list[str] | None = None) -> torch.Tensor:
        """Return reference kernel L2, counting shared kernels once and averaging active heads.

        Args:
            species: Heads contributing to the data loss; ``None`` selects all model heads.
        """
        active_heads = set(self.output_heads if species is None else species)
        if not active_heads or active_heads.difference(self.output_heads):
            msg = f"L2 species must select nonempty model heads from {list(self.output_heads)}, got {species}."
            logger.error(msg)
            raise ValueError(msg)
        penalty = next(self.parameters()).new_zeros(())
        if self.kernel_l2 == 0 and self.transformer_kernel_l2 == 0:
            return penalty
        for name, layer in self.model.named_modules():
            if isinstance(layer, nn.Linear) and name.startswith("transformer."):
                coefficient = self.transformer_kernel_l2
            elif isinstance(layer, nn.Conv1d):
                # The reference's generic kernel_regularizer does not bind separable kernels in Keras 2.11.
                if name.startswith(("separable0.", "separable1.")):
                    continue
                coefficient = self.kernel_l2
                if name.startswith("_heads."):
                    if name.split(".", 2)[1] not in active_heads:
                        continue
                    coefficient /= len(active_heads)
            else:
                continue
            if coefficient:
                penalty = penalty + coefficient * layer.weight.square().sum()
        return penalty

    def forward(self, x):
        """
        Forward pass (training path).

        Accepts either integer-encoded ``(B, L)`` or one-hot ``(B, L, 4)``
        input. Integer input is converted to one-hot, and channels-last
        format is converted to channels-first before being passed to Borzoi.

        Args:
            x: Input sequence tensor.
                 - Integer-encoded: ``(B, L)`` with values in {0..4, -1}.
                 - One-hot: ``(B, L, 4)`` (channels-last).

        Returns:
            Single-species: ``(B, output_bins, C)`` tensor.
            Multi-species: ``dict[species, (B, output_bins, C)]``.
        """
        # Convert integer-encoded input to one-hot
        if x.dim() == 2 and x.dtype in (torch.int32, torch.int64, torch.long):
            from regrex.utils.sequence_encoding import indices_to_onehot

            x = indices_to_onehot(x)  # (B, L) -> (B, L, 4)

        # Handle channels-first one-hot input (e.g. from tangermeme attribution)
        # tangermeme outputs one-hot in (B, 4, L) format, but Borzoi expects (B, L, 4).
        elif x.dim() == 3 and x.shape[1] == 4 and x.shape[2] != 4:
            # (B, 4, L) channels-first (e.g. from tangermeme) -> (B, L, 4) channels-last
            x = x.permute(0, 2, 1)

        # Validate input size
        if x.dim() == 3 and x.size(1) != self._input_length:
            msg = (
                f"Input sequence length {x.size(1)} does not match model's expected "
                f"input_length {self._input_length}. Use padding utilities from "
                f"regrex.utils.sequence_utils to adjust sequence length."
            )
            logger.error(msg)
            raise ValueError(msg)

        # Convert from channels-last (B, L, 4) to channels-first (B, 4, L)
        if x.dim() == 3 and x.size(-1) == 4:
            x = x.transpose(1, 2)  # (B, L, 4) -> (B, 4, L)

        # For multi-species models, use return_all_heads=True to run the
        # shared trunk only once instead of once per species.
        if not self.is_single_head:
            all_outputs = self.model(x, return_all_heads=True)
            # Borzoi returns {species: (B, C, output_bins)}, transpose each to (B, output_bins, C)
            return {species: out.transpose(1, 2) for species, out in all_outputs.items()}
        else:
            # Single-species: use the single head name
            species = next(iter(self.output_heads.keys()))
            output = self.model(x, head=species)
            # Transpose from (B, C, output_bins) to (B, output_bins, C)
            return output.transpose(1, 2)

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Names of output tracks (list or per-species dict)."""
        return self._target_names

    @target_names.setter
    def target_names(self, value: list[str] | dict[str, list[str]]) -> None:
        self._target_names = value

    @property
    def input_length(self) -> int:
        """Input sequence length in base pairs."""
        return self._input_length

    @property
    def bin_size(self) -> int:
        """Number of base pairs per output bin."""
        return self._bin_size

    @property
    def output_bins(self) -> int:
        """Number of output bins (temporal dimension)."""
        return self._output_bins

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Named groups for selective freezing during finetuning.

        Returns:
            Dict mapping group names to module path patterns for Borzoi:
            - "backbone": Full Borzoi model
            - "conv_tower": Early convolutional layers (``model.conv_dna``, ``model.res_tower``)
            - "transformer": Transformer layers (``model.transformer``)
            - "head": Output head layers (``model._heads``)
        """
        return {
            "backbone": ["model"],
            "conv_tower": ["model.conv_dna", "model.res_tower"],
            "transformer": ["model.transformer"],
            "head": ["model._heads"],
        }

    @property
    def receptive_field(self) -> int:
        """
        Receptive field size in base pairs.

        For Borzoi with default settings, this is approximately the full input length
        since the model uses global attention patterns.
        """
        return self._input_length

    def disable_gradient_checkpointing(self) -> None:
        """Disable gradient checkpointing for interpretability tools (e.g., DeepLIFT/SHAP).

        Gradient checkpointing is incompatible with attribution methods that require
        multiple backward passes through the same activations.
        """
        if hasattr(self.model, "use_checkpointing"):
            self.model.use_checkpointing = False
            logger.info("Gradient checkpointing disabled on Borzoi")

    def predict_on_sequence(
        self,
        seq: torch.Tensor,
        metadata: dict,
        species: str | None = None,
        extract_design: bool = True,
    ) -> tuple[torch.Tensor | dict[str, torch.Tensor], dict]:
        """
        Convenience method for inference on sequences with automatic signal extraction.

        This method wraps the forward pass and optionally extracts only the signal
        corresponding to the original (design) region, excluding padding.

        Args:
            seq: Input sequence tensor (B, L, 4) (should match input_length)
            metadata: Metadata dict from GenomicRegionProvider.get_sequence()
            species: For multi-species models, which species to return (None = all)
            extract_design: If True, extract only bins corresponding to design region

        Returns:
            Tuple of (predictions, info_dict):
                - predictions: Model output, either full or cropped to design region
                    - If extract_design=True: (B, design_bins, C)
                    - If extract_design=False: (B, output_bins, C)
                - info_dict: Dictionary with extraction details

        Examples:
            >>> # Get sequence with padding
            >>> seq, metadata = seq_provider.get_sequence(
            ...     "chr9:72898724-72898941",
            ...     sequence_length=model.input_length,
            ...     bin_size=model.bin_size
            ... )
            >>> # Run inference and extract signal for design region only
            >>> predictions, info = model.predict_on_sequence(seq, metadata, species="human")
            >>> # predictions shape: (1, design_bins, 7611)
        """
        from regrex.utils.sequence_utils import compute_output_bin_mapping, extract_sequence_signal

        # Run model
        output = self.forward(seq)

        # Handle multi-species output
        if isinstance(output, dict):
            if species is None:
                # Return all species
                if extract_design:
                    extracted = {}
                    for sp, sp_output in output.items():
                        extracted[sp] = extract_sequence_signal(sp_output, metadata, self._bin_size, self._input_length)
                    output = extracted
            else:
                # Return specific species
                if species not in output:
                    msg = f"Species '{species}' not in model outputs. Available: {list(output.keys())}"
                    logger.error(msg)
                    raise ValueError(msg)
                output = output[species]
                if extract_design:
                    output = extract_sequence_signal(output, metadata, self._bin_size, self._input_length)
        else:
            # Single-species output
            if extract_design:
                output = extract_sequence_signal(output, metadata, self._bin_size, self._input_length)

        # Compute bin mapping info
        bin_info = compute_output_bin_mapping(metadata, self._bin_size, self._output_bins, self._input_length)

        info = {
            "extracted_design": extract_design,
            "bin_mapping": bin_info,
            "metadata": metadata,
        }

        return output, info

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass on one-hot input (design/generation path).

        Borzoi expects ``(B, 4, L)`` channels-first input.
        For multi-species models, selects the requested species head.

        Parameters
        ----------
        x
            One-hot sequence, channels-last: ``(B, input_length, 4)``.
        species
            For multi-species models, which species head to use.
            Required when the model has multiple output heads.

        Returns
        -------
        Model predictions: ``(B, output_bins, C)``.
        """
        # Convert from channels-last to channels-first
        if x.dim() == 3 and x.size(-1) == 4:
            x = x.transpose(1, 2)  # (B, L, 4) -> (B, 4, L)

        # Handle multi-species models
        if not self.is_single_head:
            if species is None:
                msg = f"Multi-species model requires 'species' argument. Available species: {list(self.output_heads.keys())}"
                logger.error(msg)
                raise ValueError(msg)
            if species not in self.output_heads:
                msg = f"Species '{species}' not in model outputs. Available: {list(self.output_heads.keys())}"
                logger.error(msg)
                raise ValueError(msg)
            out = self.model(x, head=species)
        else:
            # Single-species: use the single head name
            species_name = next(iter(self.output_heads.keys()))
            out = self.model(x, head=species_name)

        # Transpose from (B, C, output_bins) to (B, output_bins, C)
        return out.transpose(1, 2)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "johahi/borzoi-replicate-0",
        targets_dir: str | Path | None = None,
        input_length: int = BORZOI_DEFAULT_INPUT_LENGTH,
        bin_size: int = BORZOI_DEFAULT_BIN_SIZE,
        output_bins: int = BORZOI_DEFAULT_OUTPUT_BINS,
        token: str | None = None,
        **kwargs,
    ):
        """
        Load pretrained Borzoi model with target names from HuggingFace.

        Args:
            model_name: HuggingFace model identifier (default: johahi/borzoi-replicate-0)
            targets_dir: Directory containing targets_human.txt and targets_mouse.txt.
                        If None, assumes data/ directory in repository root.
            input_length: Input sequence length in base pairs
            bin_size: Base pairs per output bin
            output_bins: Number of output bins
            **kwargs: Additional kwargs (ignored, for compatibility)

        Returns:
            BorzoiWrapper instance with loaded pretrained weights

        Example:
            >>> wrapper = BorzoiWrapper.from_pretrained()
            >>> wrapper.target_names['human']  # List of human target names
            >>> wrapper.target_names['mouse']  # List of mouse target names
        """
        # Warn about unused kwargs (e.g., use_tf_gamma from Enformer configs)
        if kwargs:
            logger.debug(f"Ignoring unused kwargs for Borzoi: {list(kwargs.keys())}")
        # Load pretrained Borzoi
        logger.info(f"Loading pretrained Borzoi model: {model_name}")
        borzoi_model = Borzoi.from_pretrained(model_name, token=token)
        borzoi_model.eval()

        # Determine targets directory
        if targets_dir is None:
            from importlib.resources import files

            targets_dir = Path(str(files("regrex.data") / "borzoi_targets"))
        else:
            targets_dir = Path(targets_dir)

        if not targets_dir.exists():
            logger.warning(f"Targets directory not found: {targets_dir}")
            logger.warning("Target names will not be loaded. Specify targets_dir if needed.")

        # Load target names
        target_names = {}
        for species in ["human", "mouse"]:
            target_file = targets_dir / f"targets_{species}.txt"
            if target_file.exists():
                target_names[species] = load_pretrained_target_names(target_file)
                logger.info(f"Loaded {len(target_names[species])} {species} targets")
            else:
                logger.warning(f"Target file not found: {target_file}")

        # Create wrapper instance without calling __init__
        # This avoids recreating the model
        wrapper = cls.__new__(cls)
        nn.Module.__init__(wrapper)

        wrapper.model = borzoi_model
        # Extract output_heads from config if available
        if hasattr(borzoi_model, "config") and hasattr(borzoi_model.config, "output_heads"):
            wrapper.output_heads = borzoi_model.config.output_heads
        else:
            # Infer from target_names
            wrapper.output_heads = {species: len(names) for species, names in target_names.items()}
        wrapper.is_single_head = len(wrapper.output_heads) == 1
        wrapper._target_names = target_names
        wrapper.kernel_l2 = 0.0
        wrapper.transformer_kernel_l2 = 0.0

        # The pretrained Borzoi decides its own crop (``bins_to_return`` when
        # ``return_center_bins_only``, else the upstream default). The declared
        # ``output_bins`` must be the crop actually applied, so predict_on_design and
        # the training mask compute the right bin indices.
        actual_output_bins = int(borzoi_model.crop.target_length)
        if actual_output_bins != output_bins:
            logger.warning(
                f"Pretrained model crops to {actual_output_bins} center bins, overriding output_bins={output_bins}."
            )
        _set_output_crop(borzoi_model, actual_output_bins)
        cls.constraints.check(
            input_length=input_length, bin_size=bin_size, output_bins=actual_output_bins, subject="BorzoiWrapper"
        )

        wrapper._input_length = input_length
        wrapper._bin_size = bin_size
        wrapper._output_bins = actual_output_bins

        logger.debug("Successfully loaded pretrained Borzoi")
        logger.debug(f"  Output heads: {list(wrapper.output_heads.keys())}")
        logger.debug(f"  Species with target names: {list(target_names.keys())}")
        logger.debug(
            f"  Model specs: input_length={wrapper._input_length}, bin_size={wrapper._bin_size}, output_bins={wrapper._output_bins}"
        )

        return wrapper


def create_borzoi(
    target_names: list[str] | dict[str, list[str]],
    species_list: list[str] | None = None,
    **model_config,
) -> BorzoiWrapper:
    """
    Factory function to create a BorzoiWrapper from config kwargs.

    Parameters
    ----------
    target_names
        Track names. List for single-species, dict for multi-species.
    species_list
        Species names. ``None`` infers single-species (list target_names)
        or multi-species (dict target_names) automatically.
    **model_config
        All other BorzoiWrapper constructor kwargs (from Hydra config).

    Returns
    -------
    Initialized BorzoiWrapper with output heads and target_names set.
    """
    # Infer species_list from target_names if not provided
    if species_list is None:
        if isinstance(target_names, dict):
            species_list = list(target_names.keys())
        else:
            species_list = ["head"]

    logger.debug(f"Creating Borzoi model for species: {species_list}")
    logger.debug(
        f"Target names count: {len(target_names) if isinstance(target_names, list) else {k: len(v) for k, v in target_names.items()}}"
    )
    logger.debug(f"Model config: {model_config}")

    # Build output_heads from target_names
    if isinstance(target_names, dict):
        missing_species = set(species_list) - set(target_names.keys())
        if missing_species:
            msg = f"Species in species_list not found in target_names: {missing_species}"
            logger.error(msg)
            raise ValueError(msg)
        output_heads = {species: len(target_names[species]) for species in species_list}
        logger.debug(f"Output heads for multi-species: {output_heads}")
    else:
        # Single-species mode: keep a stable head name for checkpoint compatibility.
        single_head_name = "head"
        if len(species_list) == 1:
            if species_list[0] != single_head_name:
                logger.warning(
                    f"Single-species model with species_list={species_list} should use head name '{single_head_name}' "
                    f"for checkpoint compatibility. Overriding head name to '{single_head_name}'."
                )
        else:
            msg = f"target_names must be a dict for multi-species mode (species_list={species_list})"
            logger.error(msg)
            raise ValueError(msg)
        # Normalize species_list and construct output_heads with a fixed head name.
        species_list = [single_head_name]
        output_heads = {single_head_name: len(target_names)}

    logger.debug(f"Output heads: {output_heads}")

    bw = BorzoiWrapper(output_heads=output_heads, **model_config)
    bw.target_names = target_names

    return bw


def load_borzoi_from_lightning_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | None = None,
) -> torch.nn.Module:
    """
    Load Borzoi model from a Lightning checkpoint (.ckpt file).

    For retrained models (BaseLightningModule checkpoints), returns a
    BorzoiWrapper.

    Architecture parameters (input_length, bin_size, output_bins) are
    extracted from the checkpoint's saved hyperparameters.  If the
    checkpoint predates this convention, canonical Borzoi defaults are
    used.

    Args:
        checkpoint_path: Path to the Lightning .ckpt file
        map_location: Device to load checkpoint onto (e.g., 'cpu', 'cuda:0').
                     If None, loads to same device as when saved.

    Returns:
        Model instance (BorzoiWrapper) with loaded weights

    Example:
        >>> model = load_borzoi_from_lightning_checkpoint("path/to/checkpoint.ckpt")
        >>> model.eval()
    """
    from regrex.models.lightning_module import BaseLightningModule

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        msg = f"Checkpoint not found: {checkpoint_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    logger.info(f"Loading Lightning checkpoint: {checkpoint_path}")

    # Use torch.load with weights_only=False to handle OmegaConf configs in checkpoint
    # This is safe for your own checkpoints
    checkpoint = torch.load(str(checkpoint_path), map_location=map_location, weights_only=False)

    # Extract hyperparameters from checkpoint
    hyper_parameters = checkpoint.get("hyper_parameters", {})

    # Ensure model_config has _target_ for Hydra instantiation
    model_config = hyper_parameters.get("model_config", {})
    if "_target_" not in model_config:
        model_config["_target_"] = "regrex.models.borzoi.create_borzoi"
        hyper_parameters["model_config"] = model_config

    lightning_module = BaseLightningModule(**hyper_parameters)

    # Load the state dict
    lightning_module.load_state_dict(checkpoint["state_dict"])

    # Extract the underlying model
    model = lightning_module.model
    model.eval()

    # Propagate metadata from the Lightning module to the model when missing.
    if hasattr(lightning_module, "target_names") and not hasattr(model, "target_names"):
        propagated_names: list[str] | dict[str, list[str]] = lightning_module.target_names  # type: ignore[assignment]
        model.target_names = propagated_names  # type: ignore[misc]
        target_count = len(propagated_names)
        logger.info(f"  Propagated target_names ({target_count} tracks) to model")

    if not hasattr(model, "input_length"):
        # Extract from checkpoint config, falling back to canonical defaults
        input_length = model_config.get("input_length", BORZOI_DEFAULT_INPUT_LENGTH)
        bin_size = model_config.get("bin_size", BORZOI_DEFAULT_BIN_SIZE)
        output_bins = model_config.get("output_bins", BORZOI_DEFAULT_OUTPUT_BINS)
        model.input_length = input_length  # type: ignore[misc]
        model.bin_size = bin_size  # type: ignore[misc]
        model.output_bins = output_bins  # type: ignore[misc]
        logger.info(
            f"  Set model specs from checkpoint (input_length={input_length}, bin_size={bin_size}, output_bins={output_bins})"
        )

    logger.info("Successfully loaded model from Lightning checkpoint")
    logger.info(f"  Model type: {type(model).__name__}")

    return model
