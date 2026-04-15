"""Enformer wrapper for single-species training (Mode 1)."""

from pathlib import Path

import torch
import torch.nn as nn
from enformer_pytorch import Enformer

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

# Canonical architecture specs for the published Enformer model.
# Used as defaults when configs don't specify values explicitly.
# All call sites should prefer config-provided values over these.
ENFORMER_DEFAULT_INPUT_LENGTH: int = 196_608
ENFORMER_DEFAULT_BIN_SIZE: int = 128
ENFORMER_DEFAULT_OUTPUT_BINS: int = 896


def load_pretrained_target_names(filepath: str | Path) -> list[str]:
    """
    Load target names from tab-separated file.

    Args:
        filepath: Path to targets file (e.g., targets_human.txt)

    Returns:
        List of target descriptions
    """
    filepath = Path(filepath)

    with open(filepath) as f:
        lines = f.readlines()

    # Parse header to find description column
    header = lines[0].strip().split("\t")

    # we need both columns cause description is NOT unique
    cols = ["description", "identifier"]
    for col in cols:
        if col not in header:
            raise ValueError(f"No '{col}' column found in {filepath}")

    desc_idx = [header.index(col) for col in cols]

    # Extract descriptions
    descriptions = []
    for line in lines[1:]:
        fields = line.strip().split("\t")
        if len(fields) > max(desc_idx):
            track_id = fields[desc_idx[1]]
            desc = fields[desc_idx[0]]
            # replace spaces with underscores in desc to avoid issues with logging and file naming
            desc = desc.replace(" ", "_")
            descriptions.append(desc + "__" + track_id)

    logger.debug(f"Loaded {len(descriptions)} target names from {filepath}")
    return descriptions


class EnformerWrapper(BaseModel):
    """
    Enformer wrapper that provides a consistent interface for both
    single-species and multi-species training modes.

    Inherits from :class:`BaseModel` to satisfy the common model API.
    """

    def __init__(
        self,
        output_heads: dict[str, int],
        dim: int = 1536,
        depth: int = 11,
        heads: int = 8,
        dropout_rate: float = 0.4,
        use_checkpointing: bool = False,
        input_length: int | None = None,
        bin_size: int | None = None,
        output_bins: int | None = None,
        **enformer_kwargs,
    ):
        super().__init__()

        self.output_heads = output_heads
        self.is_single_head = len(output_heads) == 1
        self._target_names: dict[str, list[str]] | list[str] = []  # to be set via property

        # Extract model specifications with backward compatibility
        if input_length is not None:
            self._input_length = input_length
        else:
            # Backward compatibility: compute from dim
            dim_divisible_by = enformer_kwargs.get("dim_divisible_by", 128)
            self._input_length = dim * dim_divisible_by
            logger.warning(
                f"Using deprecated dim-based computation for input_length: {self._input_length}. "
                f"Add 'input_length: {self._input_length}' to model config."
            )

        self._bin_size = bin_size if bin_size is not None else ENFORMER_DEFAULT_BIN_SIZE
        self._output_bins = output_bins if output_bins is not None else ENFORMER_DEFAULT_OUTPUT_BINS

        # Validate consistency
        if input_length is not None and bin_size is not None:
            expected_dim = input_length // bin_size
            if dim != expected_dim:
                logger.warning(
                    f"Model config inconsistency: dim={dim} but input_length//bin_size={expected_dim}. "
                    f"Using input_length={input_length} as source of truth."
                )

        self.model = Enformer.from_hparams(
            dim=dim,
            depth=depth,
            heads=heads,
            output_heads=output_heads,
            dropout_rate=dropout_rate,
            use_checkpointing=use_checkpointing,
            **enformer_kwargs,
        )

    def forward(self, seq):
        """
        Forward pass (training path).

        Accepts either integer-encoded ``(B, L)`` or one-hot ``(B, L, 4)``
        input.  Integer input is converted to one-hot using the project's
        canonical :func:`~enhancerdesigner.utils.sequence_encoding.indices_to_onehot`
        before being passed to the upstream Enformer.

        Args:
            seq: Input sequence tensor.
                 - Integer-encoded: ``[B, L]`` with values in {0..4, -1}.
                 - One-hot: ``[B, L, 4]`` (channels-last).

        Returns:
            Single-species: ``[B, T, F]`` tensor.
            Multi-species: ``dict[species, [B, T, F]]``.
        """
        # Convert integer-encoded input to one-hot
        if seq.dim() == 2 and seq.dtype in (torch.int8, torch.int32, torch.int64, torch.long):
            from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

            seq = indices_to_onehot(seq)  # (B, L) -> (B, L, 4)
        elif seq.dim() == 3 and seq.shape[1] == 4 and seq.shape[2] != 4:
            # (B, 4, L) channels-first (e.g. from tangermeme) -> (B, L, 4) channels-last
            seq = seq.permute(0, 2, 1)

        # Validate input size
        if seq.dim() == 3 and seq.size(1) != self._input_length:
            raise ValueError(
                f"Input sequence length {seq.size(1)} does not match model's expected "
                f"input_length {self._input_length}. Use padding utilities from "
                f"enhancerdesigner.utils.sequence_utils to adjust sequence length."
            )

        output = self.model(seq)

        if self.is_single_head:
            return next(iter(output.values()))

        return output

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
    def receptive_field(self) -> int:
        """
        Receptive field size in base pairs.

        For Enformer with default settings, this is approximately the full input length
        since the model uses global attention patterns.
        """
        return self._input_length

    def predict_on_sequence(
        self,
        seq: torch.Tensor,
        metadata: dict,
        species: str | None = None,
        extract_design: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """
        Convenience method for inference on sequences with automatic signal extraction.

        This method wraps the forward pass and optionally extracts only the signal
        corresponding to the original (design) region, excluding padding.

        Args:
            seq: Input sequence tensor [B, L, 4] (should match input_length)
            metadata: Metadata dict from GenomicRegionProvider.get_sequence()
            species: For multi-species models, which species to return (None = all)
            extract_design: If True, extract only bins corresponding to design region

        Returns:
            Tuple of (predictions, info_dict):
                - predictions: Model output, either full or cropped to design region
                    - If extract_design=True: [B, design_bins, tracks]
                    - If extract_design=False: [B, output_bins, tracks]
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
            >>> # predictions shape: [1, design_bins, 5313]
        """
        from enhancerdesigner.utils.sequence_utils import compute_output_bin_mapping, extract_sequence_signal

        # Run model
        output = self.forward(seq)

        # Handle multi-species output
        if isinstance(output, dict):
            if species is None:
                # Return all species
                if extract_design:
                    extracted = {}
                    for sp, sp_output in output.items():
                        extracted[sp] = extract_sequence_signal(sp_output, metadata, self._bin_size)
                    output = extracted
            else:
                # Return specific species
                if species not in output:
                    raise ValueError(f"Species '{species}' not in model outputs. Available: {list(output.keys())}")
                output = output[species]
                if extract_design:
                    output = extract_sequence_signal(output, metadata, self._bin_size)
        else:
            # Single-species output
            if extract_design:
                output = extract_sequence_signal(output, metadata, self._bin_size)

        # Compute bin mapping info
        bin_info = compute_output_bin_mapping(metadata, self._bin_size, self._output_bins)

        info = {
            "extracted_design": extract_design,
            "bin_mapping": bin_info,
            "metadata": metadata,
        }

        return output, info

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass on one-hot input (design/generation path).

        Enformer accepts ``(B, L, 4)`` directly — no conversion needed.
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
        Model predictions: ``(B, output_bins, num_tracks)``.
        """
        out = self.forward(x)

        # Handle multi-species dict output
        if isinstance(out, dict):
            if species is None:
                raise ValueError(
                    f"Multi-species model requires 'species' argument. Available species: {list(out.keys())}"
                )
            if species not in out:
                raise ValueError(f"Species '{species}' not in model outputs. Available: {list(out.keys())}")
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
    ):
        """
        Load pretrained Enformer model with target names from HuggingFace.

        Args:
            model_name: HuggingFace model identifier (default: EleutherAI/enformer-official-rough)
            targets_dir: Directory containing targets_human.txt and targets_mouse.txt.
                        If None, assumes data/ directory in repository root.
            use_tf_gamma: Whether to use TensorFlow gamma positions
            input_length: Input sequence length in base pairs
            bin_size: Base pairs per output bin
            output_bins: Number of output bins

        Returns:
            EnformerWrapper instance with loaded pretrained weights

        Example:
            >>> wrapper = EnformerWrapper.from_pretrained()
            >>> wrapper.target_names['human']  # List of human target names
            >>> wrapper.target_names['mouse']  # List of mouse target names
        """
        from enformer_pytorch.modeling_enformer import from_pretrained as enformer_from_pretrained

        # Load pretrained Enformer
        logger.info(f"Loading pretrained Enformer model: {model_name}")
        enformer_model = enformer_from_pretrained(model_name, use_tf_gamma=use_tf_gamma)
        enformer_model.eval()

        # Determine targets directory
        if targets_dir is None:
            # Assume it's in the repository structure: repo_root/data/
            targets_dir = Path(__file__).parent.parent.parent / "data" / "enformer_targets"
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

    def get_finetuning_wrapper(self, num_tracks: int = None, species: str = None, **adapter_kwargs):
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
            HeadAdapterWrapper instance ready for fine-tuning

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
                raise ValueError(f"Must provide either num_tracks or species. Available species: {available}")
            if species not in self.target_names:
                raise ValueError(
                    f"Species '{species}' not found in target_names. Available: {list(self.target_names.keys())}"
                )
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
        Species names. ``None`` infers single-species (list target_names)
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
    logger.debug(f"Target names: {target_names}")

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


class HeadAdapterWrapperCompat(BaseModel):
    """
    Wrapper to make HeadAdapterWrapper compatible with BaseModel interface.
    
    HeadAdapterWrapper from enformer_pytorch.finetune doesn't inherit from BaseModel
    and lacks methods like forward_onehot() and list_layers(). This wrapper provides
    those methods while delegating to the underlying HeadAdapterWrapper.
    """

    def __init__(self, head_adapter, disable_checkpointing: bool = True):
        """
        Args:
            head_adapter: HeadAdapterWrapper instance from fine-tuned checkpoint
            disable_checkpointing: Whether to disable gradient checkpointing for interpretability
        """
        super().__init__()
        self.model = head_adapter
        
        # Model specs (set by load_enformer_from_lightning_checkpoint)
        self._input_length = None
        self._bin_size = None
        self._output_bins = None
        self._target_names = []
        
        # Disable gradient checkpointing for interpretability (gradient-based attribution)
        if disable_checkpointing:
            self._disable_checkpointing()
    
    def _disable_checkpointing(self):
        """Disable gradient checkpointing for interpretability."""
        logger.info("  Disabling gradient checkpointing for interpretability...")
        
        # HeadAdapterWrapper has .enformer attribute
        if hasattr(self.model, "enformer"):
            enformer = self.model.enformer
            if hasattr(enformer, "use_checkpointing"):
                enformer.use_checkpointing = False
                logger.info("    - Disabled use_checkpointing on Enformer")
            
            # Also disable in transformer blocks if they exist
            if hasattr(enformer, "_trunk") and hasattr(enformer._trunk, "_transformer"):
                for block in enformer._trunk._transformer:
                    if hasattr(block, "use_checkpointing"):
                        block.use_checkpointing = False
                logger.info("    - Disabled checkpointing in transformer blocks")
        
        logger.info("    - Gradient checkpointing fully disabled")

    def forward(self, seq):
        """Forward pass (training path) - accepts integer-encoded or one-hot input.

        Accepts:
          - (B, L) integer-encoded
          - (B, L, 4) one-hot channels-last
          - (B, 4, L) one-hot channels-first (used by tangermeme attribution)
        """
        if seq.dim() == 2 and seq.dtype in (torch.int8, torch.int32, torch.int64, torch.long):
            from enhancerdesigner.utils.sequence_encoding import indices_to_onehot
            seq = indices_to_onehot(seq)  # (B, L) -> (B, L, 4)
        elif seq.dim() == 3 and seq.shape[1] == 4 and seq.shape[2] != 4:
            # (B, 4, L) channels-first (e.g. from tangermeme) -> (B, L, 4) channels-last
            seq = seq.permute(0, 2, 1)

        return self.model(seq)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass on one-hot input (design/generation path).
        
        Args:
            x: One-hot sequence, channels-last: (B, input_length, 4)
            species: Unused for single-head models
            
        Returns:
            Model predictions: (B, output_bins, num_tracks)
        """
        return self.model(x)

    @property
    def target_names(self):
        """Names of output tracks."""
        return self._target_names

    @target_names.setter
    def target_names(self, value):
        self._target_names = value

    @property
    def input_length(self) -> int:
        """Input sequence length in base pairs."""
        return self._input_length

    @input_length.setter
    def input_length(self, value: int):
        self._input_length = value

    @property
    def bin_size(self) -> int:
        """Number of base pairs per output bin."""
        return self._bin_size

    @bin_size.setter
    def bin_size(self, value: int):
        self._bin_size = value

    @property
    def output_bins(self) -> int:
        """Number of output bins (temporal dimension)."""
        return self._output_bins

    @output_bins.setter
    def output_bins(self, value: int):
        self._output_bins = value

    @property
    def num_tracks(self) -> int:
        """Number of output tracks."""
        return len(self._target_names) if self._target_names else 0

    def list_layers(self) -> list[str]:
        """Return the names of all submodules that can be hooked for embeddings."""
        return sorted(name for name, _ in self.named_modules() if name)


def load_enformer_from_lightning_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | None = None,
    input_length: int = ENFORMER_DEFAULT_INPUT_LENGTH,
    bin_size: int = ENFORMER_DEFAULT_BIN_SIZE,
    output_bins: int = ENFORMER_DEFAULT_OUTPUT_BINS,
) -> torch.nn.Module:
    """
    Load Enformer model from a Lightning checkpoint (.ckpt file).

    For retrained models (BaseLightningModule checkpoints), returns an
    EnformerWrapper.  For finetuned models (EnformerFinetuningModule checkpoints),
    returns a HeadAdapterWrapperCompat that wraps HeadAdapterWrapper to provide
    BaseModel interface compatibility.

    Args:
        checkpoint_path: Path to the Lightning .ckpt file
        map_location: Device to load checkpoint onto (e.g., 'cpu', 'cuda:0').
                     If None, loads to same device as when saved.
        input_length: Input sequence length in base pairs
        bin_size: Base pairs per output bin
        output_bins: Number of output bins

    Returns:
        Model instance (EnformerWrapper or HeadAdapterWrapper) with loaded weights

    Example:
        >>> model = load_enformer_from_lightning_checkpoint("path/to/checkpoint.ckpt")
        >>> model.eval()
    """
    from enhancerdesigner.models.lightning_enformer_finetune import EnformerFinetuningModule
    from enhancerdesigner.models.lightning_module import BaseLightningModule

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info(f"Loading Lightning checkpoint: {checkpoint_path}")

    # Use torch.load with weights_only=False to handle OmegaConf configs in checkpoint
    # This is safe for your own checkpoints
    checkpoint = torch.load(str(checkpoint_path), map_location=map_location, weights_only=False)

    # Extract hyperparameters from checkpoint
    hyper_parameters = checkpoint.get("hyper_parameters", {})

    # Finetuned checkpoints have pretrained_model_name in model_config
    is_finetuned = "pretrained_model_name" in hyper_parameters.get("model_config", {})

    lightning_module: BaseLightningModule | EnformerFinetuningModule
    if is_finetuned:
        lightning_module = EnformerFinetuningModule(**hyper_parameters)
    else:
        # Ensure model_config has _target_ for Hydra instantiation
        model_config = hyper_parameters.get("model_config", {})
        if "_target_" not in model_config:
            model_config["_target_"] = "enhancerdesigner.models.enformer.create_enformer"
            hyper_parameters["model_config"] = model_config
        lightning_module = BaseLightningModule(**hyper_parameters)

    # Load the state dict
    lightning_module.load_state_dict(checkpoint["state_dict"])

    # Extract the underlying model
    model = lightning_module.model
    model.eval()

    # Wrap HeadAdapterWrapper for BaseModel compatibility
    if is_finetuned:
        logger.info("  Wrapping HeadAdapterWrapper for BaseModel compatibility")
        wrapper = HeadAdapterWrapperCompat(model)
        wrapper.input_length = input_length
        wrapper.bin_size = bin_size
        wrapper.output_bins = output_bins
        if hasattr(lightning_module, "target_names"):
            wrapper.target_names = lightning_module.target_names
            logger.info(f"  Set target_names ({len(wrapper.target_names)} tracks) on wrapper")
        model = wrapper
    else:
        # For non-finetuned models, propagate metadata if missing
        if hasattr(lightning_module, "target_names") and not hasattr(model, "target_names"):
            model.target_names = lightning_module.target_names
            logger.info(f"  Propagated target_names ({len(model.target_names)} tracks) to model")

        if not hasattr(model, "input_length"):
            model.input_length = input_length
            model.bin_size = bin_size
            model.output_bins = output_bins
            logger.info(f"  Set model specs (input_length={input_length}, bin_size={bin_size}, output_bins={output_bins})")

    logger.info("Successfully loaded model from Lightning checkpoint")
    logger.info(f"  Model type: {type(model).__name__}")

    return model
