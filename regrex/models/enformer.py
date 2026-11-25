"""Enformer wrapper for single- and multi-species training."""

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
import torch
import torch.nn as nn
from einops import rearrange
from enformer_pytorch import Enformer
from torch.utils.checkpoint import checkpoint_sequential

from regrex.models.base import BaseModel, ModelConstraints
from regrex.models.output_crop import ExactOutputCrop
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from enformer_pytorch.finetune import HeadAdapterWrapper

logger = setup_logger(__name__)

# Canonical architecture specs for the published Enformer model.
# Used as defaults when configs don't specify values explicitly.
# All call sites should prefer config-provided values over these.
ENFORMER_DEFAULT_INPUT_LENGTH: int = 196_608
ENFORMER_DEFAULT_BIN_SIZE: int = 128
ENFORMER_DEFAULT_OUTPUT_BINS: int = 896
ENFORMER_DEFAULT_DIM: int = 1536


# Upstream (enformer-pytorch) does not expose use_reentrant; this shim enables
# non-reentrant checkpointing for DDP with unused-parameter detection. Keep
# until upstream supports selecting that mode.
def _trunk_checkpointed_non_reentrant(model: Any, x: torch.Tensor) -> torch.Tensor:
    x = rearrange(x, "B L C -> B C L")
    x = model.stem(x)
    x = model.conv_tower(x)
    x = rearrange(x, "B C L -> B L C")
    x = checkpoint_sequential(model.transformer, len(model.transformer), x, use_reentrant=False)
    x = model.crop_final(x)
    return model.final_pointwise(x)


def load_pretrained_target_names(
    filepath: str | Path,
    columns: list[str] | None = None,
) -> list[str]:
    """Load target names from a tab-separated targets file.

    Each target name is built by joining the requested *columns* with `"__"`
    after replacing spaces and colons with underscores.

    Parameters
    ----------
    filepath
        Path to a TSV targets file (e.g. `targets_human.txt`).
    columns
        Column names to combine into the target name.  Defaults to
        `["description", "identifier"]`.

    Returns
    -------
    list[str]
        One target name per row.
    """
    if columns is None:
        columns = ["description", "identifier"]

    filepath = Path(filepath)
    df = pd.read_csv(filepath, sep="\t")

    missing = [c for c in columns if c not in df.columns]
    if missing:
        msg = f"Required column(s) {missing} not found in targets file: {filepath}"
        logger.error(msg)
        raise ValueError(msg)

    for col in columns:
        df[col] = df[col].astype(str).str.replace(" ", "_").str.replace(":", "_")

    target_names = df[columns].agg("__".join, axis=1).tolist()
    logger.debug(f"Loaded {len(target_names)} target names from {filepath}")
    return target_names


def _set_output_crop(enformer: Enformer, output_bins: int) -> None:
    """Make *enformer* return exactly `output_bins` bins, in place of its upstream crop."""
    from enformer_pytorch.modeling_enformer import TargetLengthCrop

    trunk = enformer._trunk
    if not isinstance(trunk[-2], TargetLengthCrop):
        msg = (
            f"Expected the upstream Enformer crop at _trunk[-2], found {type(trunk[-2]).__name__}; "
            "the installed enformer-pytorch layout changed."
        )
        logger.error(msg)
        raise TypeError(msg)
    crop = ExactOutputCrop(output_bins)
    # Normal execution runs ``_trunk`` (so ``_trunk[-2]``); checkpointed execution calls
    # ``crop_final`` directly. Both must be the same instance so ``set_target_length`` (which
    # writes ``_trunk[-2].target_length``) reaches either path.
    trunk[-2] = crop
    enformer.crop_final = crop
    enformer.target_length = output_bins


def _output_crop(enformer: Enformer) -> ExactOutputCrop:
    """The shared crop installed by `_set_output_crop()`."""
    crop = enformer.crop_final
    if not isinstance(crop, ExactOutputCrop) or enformer._trunk[-2] is not crop:
        msg = "Enformer output crop was replaced after construction; expected the shared ExactOutputCrop."
        logger.error(msg)
        raise TypeError(msg)
    return crop


def _check_target_length(target_length: int | None, output_bins: int) -> None:
    """Reject an upstream `target_length` that contradicts `output_bins` (the crop length)."""
    if target_length is not None and target_length != output_bins:
        msg = (
            f"Enformer target_length={target_length} contradicts output_bins={output_bins}: output_bins sets "
            "the output crop. Set output_bins only and remove target_length."
        )
        logger.error(msg)
        raise ValueError(msg)


class EnformerWrapper(BaseModel):
    """
    Enformer wrapper that provides a consistent interface for both
    single-species and multi-species training modes.

    Inherits from `BaseModel` to satisfy the common model API.
    """

    # Crop rule: output_bins <= input_length // bin_size (the target-length crop cannot grow).
    constraints = ModelConstraints("profile")

    def __init__(
        self,
        output_heads: dict[str, int],
        depth: int = 11,
        heads: int = 8,
        dropout_rate: float = 0.4,
        use_checkpointing: bool = False,
        input_length: int = ENFORMER_DEFAULT_INPUT_LENGTH,
        bin_size: int = ENFORMER_DEFAULT_BIN_SIZE,
        output_bins: int = ENFORMER_DEFAULT_OUTPUT_BINS,
        dim: int = ENFORMER_DEFAULT_DIM,
        **enformer_kwargs,
    ):
        """Initialize Enformer wrapper.

        Args:
            output_heads: Mapping from species name to number of output tracks.
            depth: Number of transformer layers.
            heads: Number of attention heads.
            dropout_rate: Dropout probability.
            use_checkpointing: Enable gradient checkpointing to save memory.
            input_length: Input sequence length in base pairs.
            bin_size: Base pairs per output bin.
            output_bins: Number of output bins; the trunk output is cropped to exactly this many
                (`ExactOutputCrop`).
            dim: Model hidden dimension.
            **enformer_kwargs (Any): Extra kwargs forwarded to `Enformer.from_hparams`. A
                `target_length` must equal `output_bins`; omit it.

        Raises:
            ValueError: `target_length` differs from `output_bins`.
        """
        super().__init__()
        _check_target_length(enformer_kwargs.pop("target_length", None), output_bins)

        self.output_heads = output_heads
        self.is_single_head = len(output_heads) == 1
        self._target_names: dict[str, list[str]] | list[str] = []  # set via target_names setter

        self._input_length = input_length
        self._bin_size = bin_size
        self._output_bins = output_bins
        self.constraints.check(
            input_length=input_length, bin_size=bin_size, output_bins=output_bins, subject="EnformerWrapper"
        )

        self.model = Enformer.from_hparams(
            dim=dim,
            depth=depth,
            heads=heads,
            output_heads=output_heads,
            dropout_rate=dropout_rate,
            use_checkpointing=use_checkpointing,
            target_length=output_bins,
            **enformer_kwargs,
        )
        _set_output_crop(self.model, output_bins)
        if use_checkpointing:
            # partial preserves the module-level function when spawn workers pickle the model.
            self.model.trunk_checkpointed = partial(_trunk_checkpointed_non_reentrant, self.model)

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:  # type: ignore[override]
        """
        Forward pass (training path).

        Accepts either integer-encoded `(B, L)` or one-hot `(B, L, 4)`
        input.  Integer input is converted to one-hot using the project's
        canonical [`indices_to_onehot()`][regrex.utils.sequence_encoding.indices_to_onehot]
        before being passed to the upstream Enformer.

        Args:
            x (torch.Tensor): Input sequence tensor.
                 - Integer-encoded: `(B, L)` with values in {0..4, -1}.
                 - One-hot: `(B, L, 4)` (channels-last).

        Returns:
            torch.Tensor | dict[str, torch.Tensor]: Single-species: `(B, output_bins, C)` tensor.
                Multi-species: `dict[species, (B, output_bins, C)]`.
        """
        # Convert integer-encoded input to one-hot
        if x.dim() == 2 and x.dtype in (torch.int32, torch.int64, torch.long):
            from regrex.utils.sequence_encoding import indices_to_onehot

            x = indices_to_onehot(x)  # (B, L) -> (B, L, 4)

        # TODO not sure that this should be taken care of here
        # Handle channels-first one-hot input (e.g. from tangermeme attribution)
        # tangermeme outputs one-hot in (B, 4, L) format, but Enformer expects (B, L, 4).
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

        self._assert_output_crop()
        output = self.model(x)

        if self.is_single_head:
            return next(iter(output.values()))

        return output

    def _assert_output_crop(self) -> None:
        """Re-apply this wrapper's `output_bins` to the shared crop before a wrapper forward.

        The upstream fine-tuning adapters (see `get_finetuning_wrapper()`) write
        `target_length` on the same crop instance to match their own targets. The wrapper's
        declared geometry stays authoritative for wrapper calls, so the crop is reset here
        rather than left at whatever the last adapter call used.
        """
        crop = _output_crop(self.model)
        if crop.target_length != self._output_bins:
            logger.debug(
                "Resetting Enformer output crop from target_length=%s to output_bins=%s for a wrapper forward.",
                crop.target_length,
                self._output_bins,
            )
            crop.target_length = self._output_bins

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
            Dict mapping group names to module path patterns for Enformer:
            - "backbone": Full Enformer model
            - "conv_tower": Convolutional tower
            - "transformer": Transformer layers
            - "head": Output head layers
        """
        return {
            "backbone": ["model"],
            "conv_tower": ["model.conv_tower"],
            "transformer": ["model.transformer"],
            "head": ["model._heads"],
        }

    @property
    def receptive_field(self) -> int:
        """
        Receptive field size in base pairs.

        For Enformer with default settings, this is approximately the full input length
        since the model uses global attention patterns.
        """
        return self._input_length

    @property
    def gradient_checkpointing(self) -> bool:
        """Whether enformer-pytorch's ``use_checkpointing`` is on."""
        return bool(getattr(self.model, "use_checkpointing", False))

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Switch enformer-pytorch's ``use_checkpointing`` on the model and its transformer blocks."""
        if hasattr(self.model, "use_checkpointing"):
            self.model.use_checkpointing = enabled
            if enabled and not isinstance(getattr(self.model, "trunk_checkpointed", None), partial):
                self.model.trunk_checkpointed = partial(_trunk_checkpointed_non_reentrant, self.model)
            logger.info("%s use_checkpointing on Enformer", "Enabled" if enabled else "Disabled")
        if hasattr(self.model, "_trunk") and hasattr(self.model._trunk, "_transformer"):
            for block in self.model._trunk._transformer:
                if hasattr(block, "use_checkpointing"):
                    block.use_checkpointing = enabled
        logger.info("Gradient checkpointing disabled on Enformer")

    def predict_on_sequence(
        self,
        seq: torch.Tensor,
        metadata: dict,
        species: str | None = None,
        extract_design: bool = True,
    ) -> tuple[torch.Tensor | dict[str, torch.Tensor], dict[str, Any]]:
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
            >>> # predictions shape: (1, design_bins, 5313)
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

        Enformer accepts `(B, L, 4)` directly — no conversion needed.
        For multi-species models, selects the requested species head.

        Parameters
        ----------
        x
            One-hot sequence, channels-last: `(B, input_length, 4)`.
        species
            For multi-species models, which species head to use.
            Required when the model has multiple output heads.

        Returns
        -------
        Model predictions: `(B, output_bins, C)`.
        """
        # Validate species before running the forward pass
        if not self.is_single_head:
            if species is None:
                msg = f"Multi-species model requires 'species' argument. Available species: {list(self.output_heads.keys())}"
                logger.error(msg)
                raise ValueError(msg)
            if species not in self.output_heads:
                msg = f"Species '{species}' not in model outputs. Available: {list(self.output_heads.keys())}"
                logger.error(msg)
                raise ValueError(msg)

        out = self.forward(x)

        # Select species from dict output
        if isinstance(out, dict):
            out = out[species]

        return out

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "EleutherAI/enformer-official-rough",
        targets_dir: str | Path = None,
        use_tf_gamma: bool = True,
        input_length: int = ENFORMER_DEFAULT_INPUT_LENGTH,
        bin_size: int = ENFORMER_DEFAULT_BIN_SIZE,
        output_bins: int = ENFORMER_DEFAULT_OUTPUT_BINS,
        token: str | None = None,
    ) -> "EnformerWrapper":
        """
        Load pretrained Enformer model with target names from HuggingFace.

        Args:
            model_name: HuggingFace model identifier (default: EleutherAI/enformer-official-rough)
            targets_dir: Directory containing targets_human.txt and targets_mouse.txt.
                        If None, assumes data/ directory in repository root.
            use_tf_gamma: Whether to use TensorFlow gamma positions
            input_length: Input sequence length in base pairs
            bin_size: Base pairs per output bin
            output_bins: Number of output bins; the pretrained model's crop is replaced to return
                exactly this many (`ExactOutputCrop`).

        Returns:
            EnformerWrapper: Instance with loaded pretrained weights.

        Example:
            >>> wrapper = EnformerWrapper.from_pretrained()
            >>> wrapper.target_names['human']  # List of human target names
            >>> wrapper.target_names['mouse']  # List of mouse target names
        """
        from enformer_pytorch.modeling_enformer import from_pretrained as enformer_from_pretrained

        # Load pretrained Enformer
        logger.info(f"Loading pretrained Enformer model: {model_name}")
        cls.constraints.check(
            input_length=input_length, bin_size=bin_size, output_bins=output_bins, subject="EnformerWrapper"
        )
        enformer_model = enformer_from_pretrained(model_name, use_tf_gamma=use_tf_gamma, token=token)
        _set_output_crop(enformer_model, output_bins)
        enformer_model.eval()

        # Determine targets directory
        if targets_dir is None:
            from importlib.resources import files

            targets_dir = Path(str(files("regrex.data") / "enformer_targets"))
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

        wrapper.model = enformer_model
        wrapper.output_heads = enformer_model.output_heads
        wrapper.is_single_head = len(enformer_model.output_heads) == 1
        wrapper._target_names = target_names

        # Set architecture specs from config (or defaults)
        wrapper._input_length = input_length
        wrapper._bin_size = bin_size
        wrapper._output_bins = output_bins

        logger.debug("Successfully loaded pretrained Enformer")
        logger.debug(f"  Output heads: {list(wrapper.output_heads.keys())}")
        logger.debug(f"  Species with target names: {list(target_names.keys())}")
        logger.debug(
            f"  Model specs: input_length={wrapper._input_length}, bin_size={wrapper._bin_size}, output_bins={wrapper._output_bins}"
        )

        return wrapper

    def get_finetuning_wrapper(
        self, num_tracks: int = None, species: str = None, **adapter_kwargs: Any
    ) -> "HeadAdapterWrapper":
        """
        Wrap the Enformer model with HeadAdapterWrapper for fine-tuning.

        This allows fine-tuning the model on new data while optionally
        freezing the pretrained Enformer backbone.

        Args:
            num_tracks: Number of output tracks. If None, inferred from species.
            species: Species to use for determining num_tracks ('human' or 'mouse').
                    Only used if num_tracks is None.
            **adapter_kwargs: Additional arguments for HeadAdapterWrapper:
                - post_transformer_embed (bool): Use embeddings after transformer
                - discrete_key_value_bottleneck (bool): Use discrete bottleneck
                - bottleneck_num_memories (int): Number of memories for bottleneck
                - bottleneck_num_codebooks (int): Number of codebooks
                - bottleneck_decay (float): Decay rate for bottleneck
                - output_activation: Activation function for output

        Returns:
            HeadAdapterWrapper: Instance ready for fine-tuning.

        Note:
            The adapter shares this wrapper's Enformer and, by default
            (`auto_set_target_length=True`), sets the output crop to the supplied target's
            bin count on every call, so adapter targets may have fewer bins than
            `output_bins` and are cropped exactly. Calls through this wrapper
            (`forward()`, `forward_onehot()`) re-apply `output_bins` first, so the
            wrapper's declared geometry is unaffected by adapter use.

        Example:
            >>> wrapper = EnformerWrapper.from_pretrained()
            >>> # Fine-tune on human data
            >>> finetuner = wrapper.get_finetuning_wrapper(species='human')
            >>> # During training:
            >>> loss = finetuner(seq, target=target, freeze_enformer=True)
        """
        from enformer_pytorch.finetune import HeadAdapterWrapper

        # Determine num_tracks
        if num_tracks is None:
            if species is None or not isinstance(self.target_names, dict):
                available = list(self.target_names.keys()) if isinstance(self.target_names, dict) else "(not set)"
                msg = f"Must provide either num_tracks or species. Available species: {available}"
                logger.error(msg)
                raise ValueError(msg)
            if species not in self.target_names:
                msg = f"Species '{species}' not found in target_names. Available: {list(self.target_names.keys())}"
                logger.error(msg)
                raise ValueError(msg)
            num_tracks = len(self.target_names[species])
            logger.info(f"Using {num_tracks} tracks for species '{species}'")

        # Create adapter wrapper
        adapter = HeadAdapterWrapper(enformer=self.model, num_tracks=num_tracks, **adapter_kwargs)

        logger.info(f"Created fine-tuning wrapper with {num_tracks} output tracks")
        logger.info("  Use freeze_enformer=True during training to freeze backbone")

        return adapter


def create_enformer(
    target_names: list[str] | dict[str, list[str]],
    species_list: list[str] | None = None,
    **model_config,
) -> EnformerWrapper:
    """
    Factory function to create an EnformerWrapper from config kwargs.

    Parameters
    ----------
    target_names
        Track names. List for single-species, dict for multi-species.
    species_list
        Species names. `None` infers single-species (list target_names)
        or multi-species (dict target_names) automatically.
    **model_config
        All other EnformerWrapper constructor kwargs (from Hydra config).

    Returns
    -------
    Initialized EnformerWrapper with output heads and target_names set.
    """
    # Infer species_list from target_names if not provided
    if species_list is None:
        if isinstance(target_names, dict):
            species_list = list(target_names.keys())
        else:
            species_list = ["head"]

    logger.debug(f"Creating Enformer model for species: {species_list}")
    logger.debug(
        f"Target names count: {len(target_names) if isinstance(target_names, list) else {k: len(v) for k, v in target_names.items()}}"
    )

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

    ew = EnformerWrapper(output_heads=output_heads, **model_config)
    ew.target_names = target_names

    return ew


def load_enformer_from_lightning_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | None = None,
) -> torch.nn.Module:
    """
    Load Enformer model from a Lightning checkpoint (.ckpt file).

    Returns a model implementing BaseModel with loaded weights and metadata.

    Args:
        checkpoint_path: Path to the Lightning .ckpt file
        map_location: Device to load checkpoint onto (e.g., 'cpu', 'cuda:0').
                     If None, loads to same device as when saved.

    Returns:
        Model implementing BaseModel (e.g., EnformerWrapper or EnformerAdapter) with loaded weights

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.

    Example:
        >>> model = load_enformer_from_lightning_checkpoint("path/to/checkpoint.ckpt")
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
    model_config = hyper_parameters.get("model_config", {})

    input_length = model_config.get("input_length", ENFORMER_DEFAULT_INPUT_LENGTH)
    bin_size = model_config.get("bin_size", ENFORMER_DEFAULT_BIN_SIZE)
    output_bins = model_config.get("output_bins", ENFORMER_DEFAULT_OUTPUT_BINS)

    # Ensure model_config has _target_ for Hydra instantiation
    if "_target_" not in model_config:
        model_config["_target_"] = "regrex.models.enformer.create_enformer"
        hyper_parameters["model_config"] = model_config
    # Checkpoints saved before the torchmetrics refactor (ea5670a, 2026-03-16)
    # do not store train_metrics_config / val_metrics_config.  Inject the
    # canonical PearsonCorr metric so the module reconstructs without error.
    _default_metric = [{"_target_": "regrex.training.metrics.PearsonCorrPerSamplePerTarget"}]
    if "train_metrics_config" not in hyper_parameters or "val_metrics_config" not in hyper_parameters:
        logger.warning(
            "Checkpoint predates the torchmetrics refactor (ea5670a, 2026-03-16) and does not "
            "store train_metrics_config / val_metrics_config. Injecting PearsonCorrPerSamplePerTarget "
            "as the default metric. Re-save the checkpoint to silence this warning. "
            "This compatibility will be removed in a future release."
        )
    hyper_parameters.setdefault("train_metrics_config", _default_metric)
    hyper_parameters.setdefault("val_metrics_config", _default_metric)
    lightning_module = BaseLightningModule(**hyper_parameters)

    # Load the state dict
    lightning_module.load_state_dict(checkpoint["state_dict"])

    # Extract the underlying model
    model = lightning_module.model
    model.eval()

    # For retrained EnformerWrapper models, propagate metadata when missing
    # (needed for checkpoints saved before metadata was stored on the model).
    if hasattr(lightning_module, "target_names") and not hasattr(model, "target_names"):
        propagated_names = cast(list[str] | dict[str, list[str]], lightning_module.target_names)
        model.target_names = propagated_names  # type: ignore[misc]
        num_tracks = (
            len(propagated_names)
            if isinstance(propagated_names, list)
            else sum(len(v) for v in propagated_names.values())
        )
        logger.info(f"  Propagated target_names ({num_tracks} tracks) to model")

    if not hasattr(model, "input_length"):
        model.input_length = input_length  # type: ignore[misc]
        model.bin_size = bin_size  # type: ignore[misc]
        model.output_bins = output_bins  # type: ignore[misc]
        logger.info(
            f"  Set model specs from checkpoint (input_length={input_length}, bin_size={bin_size}, output_bins={output_bins})"
        )

    logger.info("Successfully loaded model from Lightning checkpoint")
    logger.info(f"  Model type: {type(model).__name__}")

    return model
