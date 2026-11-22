"""Borzoi wrapper.

The Borzoi model preset supplies the published kernel L2 coefficients.
The opt-in ``borzoi_reference`` training preset also selects Adam without weight decay.
"""

import contextlib
import math
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Literal, cast

import torch
import torch.nn as nn
from borzoi_pytorch import Borzoi
from borzoi_pytorch.pytorch_borzoi_transformer import Attention, FlashAttention
from torch.utils.checkpoint import checkpoint

from regrex.models.base import BaseModel, KernelGroup, ModelConstraints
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
# Width of upstream Borzoi's ``final_joined_convs`` output; every head is ``Conv1d(1920, tracks, 1)``.
BORZOI_HEAD_IN_CHANNELS: int = 1920
#: Fixed head attributes of upstream ``borzoi_pytorch.Borzoi``, keyed by the species they predict.
UPSTREAM_HEAD_ATTRIBUTES: dict[str, str] = {"human": "human_head", "mouse": "mouse_head"}


class _FrozenBatchNormStatistics:
    """Keep every BatchNorm running statistic in a module unchanged while its block is recomputed.

    Checkpointing runs a block's forward a second time in the backward pass. In training
    mode BatchNorm normalizes with batch statistics, so the recomputed output is the same,
    but it would update ``running_mean`` / ``running_var`` / ``num_batches_tracked`` again.
    A momentum of 0 makes that update a no-op; the counter is restored afterwards.

    PyTorch builds one recompute context per checkpointed forward and enters it on every
    backward through that forward (e.g. one input gradient per target with
    ``retain_graph=True``), so each entry saves the state afresh.
    """

    def __init__(self, module: nn.Module) -> None:
        self._norms = [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        self._saved: list[list[tuple[float | None, torch.Tensor | None]]] = []

    def __enter__(self) -> None:
        self._saved.append(
            [
                (norm.momentum, None if norm.num_batches_tracked is None else norm.num_batches_tracked.clone())
                for norm in self._norms
            ]
        )
        for norm in self._norms:
            norm.momentum = 0.0

    def __exit__(self, *exc_info: object) -> None:
        for norm, (momentum, tracked) in zip(self._norms, self._saved.pop(), strict=True):
            norm.momentum = momentum
            if tracked is not None and norm.num_batches_tracked is not None:
                norm.num_batches_tracked.copy_(tracked)


def _checkpointed_forward(module: nn.Module, *args: torch.Tensor) -> torch.Tensor:
    """Run *module*'s own ``forward`` under non-reentrant activation checkpointing while autograd records.

    Its activations are recomputed in the backward pass instead of being kept; dropout masks
    are reproduced (the RNG state is restored) and BatchNorm statistics are updated once.
    Without gradients (inference, ``torch.no_grad``) the module runs directly.
    """
    forward = type(module).forward
    if not torch.is_grad_enabled():
        return forward(module, *args)
    return checkpoint(
        forward,
        module,
        *args,
        use_reentrant=False,
        context_fn=lambda: (contextlib.nullcontext(), _FrozenBatchNormStatistics(module)),
    )


def _checkpoint_segments(borzoi: Borzoi) -> list[nn.Module]:
    """The upstream Borzoi blocks that are checkpointed: each conv-tower block, ``unet1`` and each transformer layer.

    The tower's shared max-pool keeps no activations worth recomputing and is left out.
    """
    tower = [block for block in borzoi.res_tower if not isinstance(block, nn.MaxPool1d)]
    return [*tower, borzoi.unet1, *borzoi.transformer]


def _set_gradient_checkpointing(borzoi: Borzoi, enabled: bool) -> None:
    """Turn activation checkpointing of :func:`_checkpoint_segments` on or off, in place.

    Upstream ``borzoi_pytorch`` implements no checkpointing, so each segment's ``forward``
    is overridden on the instance; parameter and buffer names, hence checkpoints, are unchanged.
    """
    for segment in _checkpoint_segments(borzoi):
        if enabled:
            _checkpoint_segment(segment)
        else:
            segment.__dict__.pop("forward", None)
            segment.__dict__.pop("_replicate_for_data_parallel", None)
    borzoi.use_checkpointing = enabled


def _checkpoint_segment(segment: nn.Module) -> None:
    """Override *segment*'s ``forward`` with :func:`_checkpointed_forward`, bound to *segment* itself.

    ``nn.DataParallel`` builds replicas from a shallow copy of each module's attributes,
    which would leave a replica's override bound to the original module and its
    parameters; the replication hook binds each replica's override to that replica.
    Partials of module-level functions keep the model picklable for spawn workers.
    """
    segment.forward = partial(_checkpointed_forward, segment)
    segment._replicate_for_data_parallel = partial(_replicate_checkpointed_segment, segment)  # type: ignore[method-assign]


def _replicate_checkpointed_segment(segment: nn.Module) -> nn.Module:
    """``nn.Module._replicate_for_data_parallel`` for a checkpointed segment: the replica checkpoints itself."""
    replica = type(segment)._replicate_for_data_parallel(segment)
    _checkpoint_segment(replica)
    return replica


def _attach_heads(borzoi: Borzoi, heads: dict[str, nn.Module]) -> None:
    """Register *heads* as ``borzoi._heads``, a species-keyed ``nn.ModuleDict``.

    Upstream ``borzoi_pytorch.Borzoi`` has only fixed ``human_head`` / ``mouse_head``
    attributes. RegRex builds it without them and keeps any number of named heads here;
    :meth:`BorzoiWrapper._run_heads` applies them. The ``model._heads.<species>`` path is
    what checkpoints, freezing groups and :class:`~regrex.models.head_adapters.BorzoiAdapter`
    address.
    """
    present = [name for name in UPSTREAM_HEAD_ATTRIBUTES.values() if hasattr(borzoi, name)]
    if present:
        msg = f"Borzoi module still has upstream heads {present}; build it without them before attaching named heads."
        logger.error(msg)
        raise ValueError(msg)
    borzoi._heads = nn.ModuleDict(heads)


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
            use_checkpointing: Recompute activations in the backward pass instead of keeping
                them (each conv-tower block, ``unet1`` and each transformer layer), trading
                compute for memory. Outputs and gradients are unchanged.
            input_length: Input sequence length in base pairs.
            bin_size: Base pairs per output bin.
            output_bins: Number of output bins.
            dim: Model hidden dimension.
            use_flash_attention: Build flashzoi attention (``flash_attn`` multi-head attention
                with rotary embeddings) instead of Borzoi's relative-position attention.
                It is a different architecture: Borzoi weights do not load into it, and it
                runs only in fp16/bf16. Requires the optional ``flash-attn`` package
                (run ``uv sync`` first, then ``uv sync --group flash-attn``).

        Raises:
            ImportError: ``use_flash_attention=True`` and ``flash-attn`` cannot be imported.
            **borzoi_kwargs: Extra kwargs forwarded to ``Borzoi.from_hparams``.
        """
        super().__init__()

        if use_flash_attention:
            try:
                import flash_attn  # noqa: F401
            except (ImportError, OSError) as exc:
                # No fallback: flashzoi attention (rotary, flash_attn MHA) is a different architecture
                # from Borzoi's, so standard attention would train another model than the one configured.
                msg = (
                    f"use_flash_attention=True needs flash-attn, which could not be imported ({exc}). "
                    "Use the Dockerfile.flash-attn image, or run `uv sync` and then `uv sync --group flash-attn`; "
                    "set use_flash_attention=false for standard Borzoi attention."
                )
                logger.error(msg)
                raise ImportError(msg) from exc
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

        # Pass bins_to_return to configure output dimensions
        logger.info(f"Creating Borzoi with dim={dim}, output_bins={self._output_bins}, bin_size={self._bin_size}")

        self.model = Borzoi.from_hparams(
            dim=dim,
            depth=depth,
            heads=heads,
            dropout_rate=dropout_rate,
            attn_dropout=attn_dropout,
            pos_dropout=pos_dropout,
            # Built without upstream's fixed human/mouse heads; the named heads attach below.
            enable_human_head=False,
            enable_mouse_head=False,
            bins_to_return=self._output_bins,  # This configures the output dimensions
            **borzoi_kwargs,
        )
        _set_output_crop(self.model, self._output_bins)
        _attach_heads(
            self.model,
            {
                species: nn.Conv1d(in_channels=BORZOI_HEAD_IN_CHANNELS, out_channels=tracks, kernel_size=1)
                for species, tracks in output_heads.items()
            },
        )
        _set_gradient_checkpointing(self.model, use_checkpointing)

    def _run_heads(self, x: torch.Tensor, species: list[str]) -> dict[str, torch.Tensor]:
        """Run the shared Borzoi trunk once on channels-first ``(B, 4, L)`` input, then each head in *species*.

        Mirrors upstream ``Borzoi.forward``: ``final_joined_convs`` after the cropped
        embeddings, then each head and ``final_softplus`` in fp32 with CUDA autocast off.

        Returns:
            ``{species: (B, C, output_bins)}``, channels-first as upstream returns it.
        """
        embeddings = self.model.final_joined_convs(self.model.get_embs_after_crop(x))
        heads = cast(nn.ModuleDict, self.model._heads)
        with torch.amp.autocast("cuda", enabled=False):
            return {name: self.model.final_softplus(heads[name](embeddings.float())) for name in species}

    @property
    def regularization_groups(self) -> Mapping[str, tuple[KernelGroup, ...]]:
        """Declare reference kernels, excluding separable kernels as in Keras 2.11."""
        return {
            "kernels": (
                KernelGroup(
                    ("model",),
                    module_types=(nn.Conv1d,),
                    exclude=("model._heads", "model.separable0", "model.separable1"),
                ),
                *(
                    KernelGroup((f"model._heads.{species}",), module_types=(nn.Conv1d,), species=species)
                    for species in self.output_heads
                ),
            ),
            "transformer": (KernelGroup(("model.transformer",), module_types=(nn.Linear,)),),
        }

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

        # The shared trunk runs once for every head; each output is (B, C, output_bins) -> (B, output_bins, C).
        outputs = self._run_heads(x, list(self.output_heads))
        if not self.is_single_head:
            return {species: out.transpose(1, 2) for species, out in outputs.items()}
        return next(iter(outputs.values())).transpose(1, 2)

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
        if self.model.use_checkpointing:
            _set_gradient_checkpointing(self.model, False)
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
            species: For species-keyed models (several heads, or any pretrained artifact),
                which head to return (None = all); a species without a head raises before
                inference. Ignored by a scratch single-head model.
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

        # A species-keyed model rejects an absent species before running any head; a scratch
        # single-head model ("head") carries no species identity and ignores it, like Enformer.
        if not self.is_single_head:
            self._check_species(species)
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

    def _check_species(self, species: str | None) -> None:
        """Raise unless *species* is ``None`` or one of this model's heads."""
        if species is not None and species not in self.output_heads:
            msg = f"Species '{species}' not in model outputs. Available: {list(self.output_heads)}"
            logger.error(msg)
            raise ValueError(msg)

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
            Which species head to use. Required for species-keyed models (several
            heads, or any pretrained artifact), where a species without a head raises.
            Ignored by a scratch single-head model, whose head has no species.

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
            self._check_species(species)
        else:
            # Single-species scratch model: its one head ("head") has no species identity, so
            # ``species`` is ignored, as for Enformer. Pretrained artifacts are species-keyed.
            species = next(iter(self.output_heads))
        out = self._run_heads(x, [species])[species]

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
        revision: str | None = None,
        use_checkpointing: bool = False,
        **kwargs,
    ):
        """
        Load a pretrained Borzoi, verifying every saved tensor, with the target names of its heads.

        The artifact's ``model.safetensors`` is loaded strictly through
        :func:`~regrex.models._borzoi_loading.load_verified_borzoi`: the published
        ``human_head.*`` / ``mouse_head.*`` names are translated exactly, every parameter and
        persistent buffer must be present with its saved shape, and each live tensor is
        compared with the saved one. The wrapper carries only the heads the artifact holds,
        so ``johahi/borzoi-replicate-0`` is human-only and ``johahi/borzoi-replicate-0-mouse``
        mouse-only; an absent species raises wherever it is requested. Outputs stay
        species-keyed (``{species: (B, output_bins, C)}``) even with one head, and
        ``forward_onehot`` needs ``species=``. The load record is
        :attr:`~regrex.models.base.BaseModel.pretrained_load`.

        Args:
            model_name: Hugging Face repo id, or a local directory holding ``config.json``
                and ``model.safetensors`` (default: johahi/borzoi-replicate-0).
            targets_dir: Directory containing ``targets_<species>.txt`` for each head.
                If None, uses the packaged ``regrex/data/borzoi_targets``.
            input_length: Input sequence length in base pairs
            bin_size: Base pairs per output bin
            output_bins: Number of output bins
            token: Hugging Face token for a private repo; used for the download only.
            revision: Hub commit, branch or tag to load (default: the repo's default
                branch). The resolved commit is recorded either way.
            use_checkpointing: Recompute activations in the backward pass to save memory
                when fine-tuning (see ``BorzoiWrapper``).
            **kwargs: Additional kwargs (ignored, for compatibility)

        Returns:
            BorzoiWrapper instance with verified pretrained weights

        Raises:
            ValueError: The artifact's tensors do not match the module exactly, or a head's
                width differs from its target names.
            FileNotFoundError: The artifact lacks its files, or a head has no targets file.

        Example:
            >>> wrapper = BorzoiWrapper.from_pretrained()
            >>> list(wrapper.output_heads)  # ['human']
            >>> wrapper.target_names["human"][:2]
        """
        from regrex.models._borzoi_loading import load_verified_borzoi

        # Warn about unused kwargs (e.g., use_tf_gamma from Enformer configs)
        if kwargs:
            logger.debug(f"Ignoring unused kwargs for Borzoi: {list(kwargs.keys())}")
        logger.info(f"Loading pretrained Borzoi model: {model_name}")
        borzoi_model, record = load_verified_borzoi(model_name, revision=revision, token=token)
        heads = {species: int(head.out_channels) for species, head in borzoi_model._heads.items()}
        _set_gradient_checkpointing(borzoi_model, use_checkpointing)

        if targets_dir is None:
            from importlib.resources import files

            targets_dir = Path(str(files("regrex.data") / "borzoi_targets"))
        else:
            targets_dir = Path(targets_dir)

        # Target names for the verified heads only; metadata for another species proves nothing.
        target_names: dict[str, list[str]] = {}
        for species, tracks in heads.items():
            target_file = targets_dir / f"targets_{species}.txt"
            if not target_file.is_file():
                msg = f"No target names for the pretrained {species!r} head: {target_file} does not exist."
                logger.error(msg)
                raise FileNotFoundError(msg)
            names = load_pretrained_target_names(target_file)
            if len(names) != tracks:
                msg = (
                    f"{target_file} names {len(names)} targets but the pretrained {species!r} head has {tracks} tracks."
                )
                logger.error(msg)
                raise ValueError(msg)
            target_names[species] = names

        # Create wrapper instance without calling __init__
        # This avoids recreating the model
        wrapper = cls.__new__(cls)
        nn.Module.__init__(wrapper)

        wrapper.model = borzoi_model
        wrapper.output_heads = heads
        # Pretrained outputs stay species-keyed even with one verified head, so every
        # consumer that selects a species from the dict rejects an absent one.
        wrapper.is_single_head = False
        wrapper._target_names = target_names
        wrapper.pretrained_load = record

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
        logger.debug(f"  Verified heads: {heads}")
        logger.debug(
            f"  Model specs: input_length={wrapper._input_length}, bin_size={wrapper._bin_size}, output_bins={wrapper._output_bins}"
        )

        return wrapper


def _truncated_unit_normal_std(bound: float) -> float:
    """Standard deviation of a standard normal truncated to ``[-bound, bound]``.

    ``Var = 1 - 2 * bound * pdf(bound) / (cdf(bound) - cdf(-bound))``; equals
    ``scipy.stats.truncnorm.std(-bound, bound)``.
    """
    pdf = math.exp(-bound * bound / 2) / math.sqrt(2 * math.pi)
    mass = math.erf(bound / math.sqrt(2))
    return math.sqrt(1 - 2 * bound * pdf / mass)


# Keras' truncated-normal ``VarianceScaling`` cuts draws at two standard deviations, which
# shrinks their spread to 0.8796 of the requested std; Keras divides the std by this factor
# (its literal ``.87962566103423978``, "scipy.stats.truncnorm.std(a=-2, b=2, loc=0., scale=1.)",
# keras/initializers VarianceScaling) so the drawn std equals ``sqrt(scale / fan_in)``.
_KERAS_TRUNCATION_BOUND = 2.0
_KERAS_TRUNCATED_NORMAL_STD = _truncated_unit_normal_std(_KERAS_TRUNCATION_BOUND)


def _keras_variance_scaling_(weight: torch.Tensor, scale: float, fan_in: int | None = None) -> None:
    """Keras ``VarianceScaling(scale, "fan_in", "truncated_normal")`` in place.

    ``scale=1`` is ``lecun_normal`` and ``scale=2`` is ``he_normal``; the bounds are two
    standard deviations of the underlying normal, as in Keras. ``fan_in`` defaults to
    PyTorch's fan-in of ``weight``.
    """
    if fan_in is None:
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(weight)
    std = math.sqrt(scale / fan_in) / _KERAS_TRUNCATED_NORMAL_STD
    bound = _KERAS_TRUNCATION_BOUND * std
    nn.init.trunc_normal_(weight, mean=0.0, std=std, a=-bound, b=bound)


def initialize_reference_weights(model: Borzoi) -> None:
    """Initialise a newly built Borzoi like the reference Borzoi recipe.

    calico/borzoi ``examples/params.json`` sets ``kernel_initializer: lecun_normal`` for
    the model and ``he_normal`` for the transformer tower, whose attention is the
    TensorFlow ``MultiheadAttention`` of the basenji/baskerville lineage (calico/basenji
    ``06ce5d387e``, ``basenji/layers.py``): projections ``he_normal``, the final output
    projection zero (``zero_initialize=True``, not overridden by the Borzoi block; borzoi-pytorch
    also zeroes it), and the
    relative-position biases ``r_w_bias``/``r_r_bias`` ``he_normal``.

    Here, in Keras' truncated form:

    * every ``nn.Conv1d`` and ``nn.Linear`` outside ``model.transformer`` (convolution
      towers, U-net, heads) gets ``lecun_normal``;
    * every ``nn.Linear`` inside ``model.transformer`` gets ``he_normal``, except each
      attention output projection (``Attention.to_out``, ``FlashAttention.mha.out_proj``),
      which is zero;
    * ``Attention.rel_content_bias``/``rel_pos_bias``, shaped ``(1, heads, 1, key)`` as in
      TensorFlow, get ``he_normal`` with Keras' fan-in for that shape (``heads``);
    * every bias of those layers is zero.

    Kernel fan-in is PyTorch's (input channels per group times kernel width).
    Normalisation layers keep their PyTorch initialisation. Draws come from the global
    torch RNG, which training seeds from the experiment seed.
    """
    output_projections = set()
    relative_biases = []
    for module in model.transformer.modules():
        if isinstance(module, Attention):
            output_projections.add(id(module.to_out))
            relative_biases += [module.rel_content_bias, module.rel_pos_bias]
        elif isinstance(module, FlashAttention):
            output_projections.add(id(module.mha.out_proj))
    tower = {id(module) for module in model.transformer.modules() if isinstance(module, nn.Linear)}
    for module in model.modules():
        if not isinstance(module, (nn.Conv1d, nn.Linear)):
            continue
        if id(module) in output_projections:
            nn.init.zeros_(module.weight)
        else:
            _keras_variance_scaling_(module.weight, scale=2.0 if id(module) in tower else 1.0)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    with torch.no_grad():
        for bias in relative_biases:
            # Keras fan-in of a (1, heads, 1, key) weight: shape[-2] * prod(shape[:-2]).
            _keras_variance_scaling_(bias, scale=2.0, fan_in=bias.shape[-2] * math.prod(bias.shape[:-2]))


def create_borzoi(
    target_names: list[str] | dict[str, list[str]],
    species_list: list[str] | None = None,
    weight_init: Literal["pytorch", "reference"] = "pytorch",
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
    weight_init
        ``"pytorch"`` keeps the PyTorch layer defaults. ``"reference"`` applies
        :func:`initialize_reference_weights` to the new model. Weights loaded afterwards
        from a checkpoint replace either initialisation.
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

    if weight_init not in ("pytorch", "reference"):
        msg = f"weight_init must be 'pytorch' or 'reference'; got {weight_init!r}"
        logger.error(msg)
        raise ValueError(msg)

    bw = BorzoiWrapper(output_heads=output_heads, **model_config)
    bw.target_names = target_names
    if weight_init == "reference":
        logger.info("Initialising Borzoi with the reference lecun_normal/he_normal scheme")
        initialize_reference_weights(bw.model)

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
    from regrex.models.checkpoint_utils import clear_pretrained_load

    clear_pretrained_load(model)  # its weights are the checkpoint's, not a pretrained artifact's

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
