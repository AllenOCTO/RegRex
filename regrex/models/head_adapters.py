"""
Model adapters for finetuning.

Provides a registry pattern for wrapping models with new prediction heads
while maintaining the BaseModel interface. Supports model-specific adapters
(e.g., EnformerAdapter wrapping enformer_pytorch.HeadAdapterWrapper) and
a generic fallback for models without custom adapters.

All adapters:
- Accept a pretrained BaseModel instance and new num_tracks
- Replace the final prediction head with a randomly-initialized head
- Preserve all BaseModel interface properties and methods
- Handle integer-encoded input via forward() (not one-hot)
"""

from abc import abstractmethod
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn as nn

from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import indices_to_onehot

logger = setup_logger(__name__)


class BaseAdapter(BaseModel):
    """
    Abstract base class for model adapters.

    Inherits from :class:`~regrex.models.base.BaseModel`, so all
    adapters are valid :class:`BaseModel` instances.  The full BaseModel API
    (``spec``, ``output_length_bp``, ``list_layers()``, ``predict_on_design()``,
    etc.) is available on every concrete adapter without any extra code.

    All adapters wrap a pretrained model and replace its prediction head.
    """

    def __init__(self, model: BaseModel, num_tracks: int):
        """
        Initialize adapter.

        Args:
            model: Pretrained model implementing BaseModel interface
            num_tracks: Number of output tracks for the new head
        """
        super().__init__()
        self.base_model = model
        self.new_num_tracks = num_tracks
        self._target_names: list[str] | dict[str, list[str]] | None = None  # Can be overridden by Lightning module

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with integer-encoded input."""
        ...

    @abstractmethod
    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """Forward pass with one-hot encoded input."""
        ...

    # BaseModel interface properties - delegate to wrapper or override
    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Target names for new head (placeholder list)."""
        # Return custom names if set, otherwise placeholder
        if self._target_names is not None:
            return self._target_names
        return [f"track_{i}" for i in range(self.new_num_tracks)]

    @target_names.setter
    def target_names(self, value: list[str] | dict[str, list[str]]) -> None:
        """Allow overriding target names."""
        self._target_names = value

    @property
    def input_length(self) -> int:
        """Delegate to base model."""
        return self.base_model.input_length

    @property
    def bin_size(self) -> int:
        """Delegate to base model."""
        return self.base_model.bin_size

    @property
    def output_bins(self) -> int:
        """Delegate to base model."""
        return self.base_model.output_bins

    @property
    def num_tracks(self) -> int:
        """Number of output tracks for new head."""
        return self.new_num_tracks

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Named groups of modules for selective freezing.

        Default implementation returns an empty dict.
        Concrete adapters should override this to expose their specific module paths.
        """
        # Not abstract: mirrors BaseModel.freezing_structure, which is also a concrete {} default.
        # Making this abstract would impose a stricter contract on adapters than on the models
        # they wrap. "No groups defined" is a valid state handled gracefully by the freezing utils.
        return {}


class EnformerAdapter(BaseAdapter):
    """
    Adapter for Enformer models using enformer_pytorch.HeadAdapterWrapper.

    Wraps the external HeadAdapterWrapper to conform to BaseModel interface.
    Handles one-hot conversion internally so that forward() accepts integer input.

    Example:
        >>> from regrex.models.enformer import EnformerWrapper
        >>> pretrained = EnformerWrapper.from_pretrained("EleutherAI/enformer-official-rough")
        >>> adapter = EnformerAdapter(pretrained, num_tracks=50)
        >>> # Now adapter implements BaseModel and can be used for finetuning
    """

    def __init__(
        self,
        model: BaseModel,
        num_tracks: int,
        post_transformer_embed: bool = False,
    ):
        """
        Initialize Enformer adapter.

        Args:
            model: Pretrained Enformer model (EnformerWrapper instance)
            num_tracks: Number of output tracks for new head
            post_transformer_embed: Use embeddings after transformer (before pointwise)
        """
        super().__init__(model, num_tracks)

        from enformer_pytorch.finetune import HeadAdapterWrapper

        from regrex.utils.sequence_encoding import indices_to_onehot

        self.indices_to_onehot = indices_to_onehot

        # Get the underlying enformer_pytorch model
        # EnformerWrapper stores it in .model attribute
        if hasattr(model, "model"):
            enformer_model = model.model
        else:
            raise ValueError(
                f"EnformerAdapter expects a model with .model attribute (EnformerWrapper), got {type(model)}"
            )

        # Wrap with HeadAdapterWrapper
        self.adapted_model = HeadAdapterWrapper(
            enformer=enformer_model,
            num_tracks=num_tracks,
            post_transformer_embed=post_transformer_embed,
        )

        logger.info(f"Created EnformerAdapter with {num_tracks} output tracks")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with integer-encoded input.

        Args:
            x: Integer-encoded sequences [B, L]

        Returns:
            Predictions [B, output_bins, num_tracks]
        """
        # Convert integer encoding to one-hot
        x_onehot = self.indices_to_onehot(x)  # [B, L, 4]

        # HeadAdapterWrapper forward returns predictions when target=None
        return self.adapted_model(x_onehot, target=None)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass with one-hot encoded input.

        Args:
            x: One-hot encoded sequences [B, L, 4]
            species: Ignored for Enformer adapter (single-species)

        Returns:
            Predictions [B, output_bins, num_tracks]
        """
        return self.adapted_model(x, target=None)

    def compute_loss(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute loss using HeadAdapterWrapper's internal loss.

        This is used by process_finetune_batch for compatibility.

        Args:
            x: One-hot encoded sequences [B, L, 4]
            target: Target values [B, output_bins, num_tracks]

        Returns:
            Scalar loss tensor
        """
        return self.adapted_model(x, target=target)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Freezing structure for EnformerAdapter.

        Paths use ``base_model.model`` to refer to the pretrained Enformer backbone,
        because PyTorch's ``named_modules()`` deduplicates shared module objects and
        the backbone is first registered under ``base_model.model``.
        ``adapted_model.to_tracks`` is the new randomly-initialized head.
        """
        return {
            "backbone": ["base_model.model"],
            "conv_tower": ["base_model.model.conv_tower"],
            "transformer": ["base_model.model.transformer"],
            "head": ["adapted_model.to_tracks"],
        }


class BorzoiAdapter(BaseAdapter):
    """
    Adapter for Borzoi models.

    Replaces the output head(s) with new randomly initialized Conv1d layers
    while preserving the pretrained backbone (trunk + transformer).

    Unlike Enformer which has an external HeadAdapterWrapper, Borzoi requires
    directly manipulating the model's _heads ModuleDict.

    Example:
        >>> from regrex.models.borzoi import BorzoiWrapper
        >>> pretrained = BorzoiWrapper.from_pretrained("johahi/borzoi-replicate-0")
        >>> adapter = BorzoiAdapter(pretrained, num_tracks=50, species="human")
        >>> # Now adapter implements BaseModel and can be used for finetuning
    """

    def __init__(
        self,
        model: BaseModel,
        num_tracks: int,
        species: str | None = None,
        **kwargs,
    ):
        """
        Initialize Borzoi adapter.

        Args:
            model: Pretrained Borzoi model (BorzoiWrapper instance)
            num_tracks: Number of output tracks for new head
            species: Species head to replace. If None, automatically selects:
                     - "human" if available, otherwise first available species
            **kwargs: Additional kwargs (ignored, for compatibility with other adapters)
        """
        super().__init__(model, num_tracks)

        # Warn about unused kwargs (e.g., post_transformer_embed from Enformer configs)
        if kwargs:
            logger.debug(f"Ignoring unused kwargs for BorzoiAdapter: {list(kwargs.keys())}")

        from regrex.utils.sequence_encoding import indices_to_onehot

        self.indices_to_onehot = indices_to_onehot

        # Get the underlying borzoi_pytorch model
        # BorzoiWrapper stores it in .model attribute
        if hasattr(model, "model"):
            borzoi_model = cast(nn.Module, model.model)
        else:
            raise ValueError(f"BorzoiAdapter expects a model with .model attribute (BorzoiWrapper), got {type(model)}")

        # Infer species if not provided
        if not hasattr(borzoi_model, "_heads"):
            raise ValueError("Borzoi model does not have _heads attribute")

        borzoi_heads = cast(nn.ModuleDict, borzoi_model._heads)
        available_species = list(borzoi_heads.keys())
        if not available_species:
            raise ValueError("Borzoi model has no output heads")

        if species is None:
            # Auto-select: prefer "human", otherwise use first available
            species = "human" if "human" in available_species else available_species[0]
            logger.info(f"Auto-selected species '{species}' from available: {available_species}")
        elif species not in available_species:
            raise ValueError(
                f"Species '{species}' not found in Borzoi model heads. Available species: {available_species}"
            )

        self.species = species

        # Replace the head with a new randomly initialized one
        # Borzoi heads are Conv1d(1920, num_tracks, 1)
        old_head = cast(nn.Conv1d, borzoi_heads[species])
        in_channels: int = old_head.in_channels  # Should be 1920

        new_head = nn.Conv1d(
            in_channels=in_channels,
            out_channels=num_tracks,
            kernel_size=1,
        )

        # Replace the head in the ModuleDict
        borzoi_heads[species] = new_head

        # Store reference to the model
        self.adapted_model = model

        logger.info(
            f"Created BorzoiAdapter for species '{species}' with {num_tracks} output tracks (in_channels={in_channels})"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with integer-encoded input.

        Args:
            x: Integer-encoded sequences [B, L]

        Returns:
            Predictions [B, output_bins, num_tracks]
        """
        # Call the adapted model (BorzoiWrapper)
        output = self.adapted_model(x)

        # If BorzoiWrapper returns a dict (multi-species), extract our species
        if isinstance(output, dict):
            if self.species not in output:
                msg = f"Species '{self.species}' not found in model outputs. Available: {list(output.keys())}"
                logger.error(msg)
                raise ValueError(msg)
            return output[self.species]

        # Single-species output
        return output

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass with one-hot encoded input.

        Args:
            x: One-hot encoded sequences [B, L, 4]
            species: Ignored - uses the species set during initialization

        Returns:
            Predictions [B, output_bins, num_tracks]
        """
        # Use the species that was set during initialization
        return self.adapted_model.forward_onehot(x, species=self.species)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Freezing structure for BorzoiAdapter.

        Paths use ``base_model.model`` because ``adapted_model`` and ``base_model`` are
        the same BorzoiWrapper object; PyTorch's ``named_modules()`` only registers it
        under the first-encountered name (``base_model``).

        - ``base_model.model`` — full Borzoi backbone (for coarse-grained freezing)
        - ``base_model.model.conv_dna``, ``base_model.model.res_tower`` — convolutional tower
        - ``base_model.model.transformer`` — transformer
        - ``base_model.model._heads.{species}`` — the replaced output head
        """
        return {
            "backbone": ["base_model.model"],
            "conv_tower": ["base_model.model.conv_dna", "base_model.model.res_tower"],
            "transformer": ["base_model.model.transformer"],
            "head": [f"base_model.model._heads.{self.species}"],
        }


class AlphaGenomeAdapter(BaseAdapter):
    """
    Adapter for AlphaGenome models.

    Replaces the output head for a target modality with a new randomly-initialized
    :class:`~alphagenome_pytorch.heads.GenomeTracksHead` for ``num_tracks`` output
    tracks. The pretrained backbone (encoder, transformer tower, embedders) is
    left intact and can be frozen via :func:`apply_freezing_config`.

    The adapter preserves the :class:`AlphaGenomeWrapper` interface, so
    :meth:`forward` and :meth:`forward_onehot` continue to accept integer-encoded
    or one-hot sequences and return ``(B, output_bins, num_tracks)``.

    Example:
        >>> from regrex.models.alphagenome import AlphaGenomeWrapper
        >>> pretrained = AlphaGenomeWrapper.from_pretrained()
        >>> adapter = AlphaGenomeAdapter(pretrained, num_tracks=50, modality="atac")
        >>> # Now adapter implements BaseModel and can be used for finetuning
    """

    def __init__(
        self,
        model: BaseModel,
        num_tracks: int,
        modality: str = "atac",
        primary_resolution: int = 128,
        **kwargs,
    ):
        """
        Initialize AlphaGenome adapter.

        Args:
            model: Pretrained :class:`~regrex.models.alphagenome.AlphaGenomeWrapper`.
            num_tracks: Number of output tracks for the new head.
            modality: Assay modality whose head to replace
                (``"atac"`` | ``"dnase"`` | ``"rna_seq"`` | ``"procap"`` |
                ``"cage"`` | ``"chip_tf"`` | ``"chip_histone"``).
            primary_resolution: Output resolution in bp (1 or 128).
                Must be supported by the chosen modality.
            **kwargs: Additional kwargs (ignored, for interface compatibility).
        """
        super().__init__(model, num_tracks)

        if kwargs:
            logger.debug(f"Ignoring unused kwargs for AlphaGenomeAdapter: {list(kwargs.keys())}")

        from alphagenome_pytorch.heads import GenomeTracksHead

        from regrex.models.alphagenome import AlphaGenomeWrapper

        if not isinstance(model, AlphaGenomeWrapper):
            raise ValueError(f"AlphaGenomeAdapter expects an AlphaGenomeWrapper instance, got {type(model).__name__}")

        ag_model = model.model  # the underlying alphagenome_pytorch.AlphaGenome

        available_modalities = list(ag_model.heads.keys())
        if modality not in ag_model.heads:
            raise ValueError(f"Modality '{modality}' not found in AlphaGenome heads. Available: {available_modalities}")

        existing_head = ag_model.heads[modality]
        if primary_resolution not in existing_head.resolutions:
            raise ValueError(
                f"Resolution {primary_resolution} not supported by modality '{modality}'. "
                f"Available resolutions: {existing_head.resolutions}"
            )

        # Replace the head for this modality with a new one for our num_tracks.
        # in_channels=None lets GenomeTracksHead use AlphaGenome's canonical dims
        # (3072 for 128 bp, TRUNK_DIM for 1 bp).
        # num_organisms=2 keeps the same organism indexing as the backbone.
        new_head = GenomeTracksHead(
            in_channels=None,
            num_tracks=num_tracks,
            resolutions=(primary_resolution,),
            num_organisms=ag_model.heads[modality].num_organisms,
        )
        ag_model.heads[modality] = new_head

        self.adapted_model = model  # same object as self.base_model
        self._modality = modality
        self._primary_resolution = primary_resolution

        logger.info(
            f"Created AlphaGenomeAdapter: modality='{modality}', "
            f"resolution={primary_resolution}bp, num_tracks={num_tracks}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with integer-encoded or one-hot input.

        Args:
            x: Integer-encoded ``[B, L]`` or one-hot ``[B, L, 4]`` sequence.

        Returns:
            Predictions ``[B, output_bins, num_tracks]``.
        """
        return self.adapted_model.forward(x)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass with one-hot input.

        Args:
            x: One-hot ``[B, L, 4]`` sequence.
            species: Unused; organism is fixed at wrapper construction time.

        Returns:
            Predictions ``[B, output_bins, num_tracks]``.
        """
        return self.adapted_model.forward_onehot(x, species=species)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Named module groups for selective freezing.

        Because :attr:`adapted_model` and :attr:`base_model` are the same object,
        PyTorch registers it under ``base_model`` in :meth:`named_modules`.
        All paths are prefixed accordingly.

        - ``backbone`` — entire AlphaGenome model.
        - ``encoder`` — CNN sequence encoder.
        - ``transformer`` — transformer tower.
        - ``embedders`` — output embedders and decoder (upstream of heads).
        - ``head`` — the replaced prediction head for the target modality.
        """
        return {
            "backbone": ["base_model.model"],
            "encoder": ["base_model.model.encoder"],
            "transformer": ["base_model.model.tower"],
            "embedders": [
                "base_model.model.decoder",
                "base_model.model.embedder_128bp",
                "base_model.model.embedder_1bp",
            ],
            "head": [f"base_model.model.heads.{self._modality}"],
        }


# AlphaGenome encoder channel dim (C in the encoder trunk output (B, C, T)).
ALPHAGENOME_ENCODER_DIM = 1536


def _build_regression_head(
    in_dim: int,
    hidden_sizes: list[int],
    dropout: float,
    activation: str,
    num_tracks: int,
) -> nn.Module:
    """Build the scalar-regression head: ``[Linear -> Dropout -> act]* -> Linear(num_tracks)``.

    Empty ``hidden_sizes`` yields a single linear layer.

    Args:
        in_dim: Input feature width (pooled encoder embedding size).
        hidden_sizes: Hidden layer widths for the MLP; empty for a single linear layer.
        dropout: Dropout applied after each hidden layer.
        activation: Hidden-layer activation, ``"relu"`` or ``"gelu"``.
        num_tracks: Number of output tracks.
    """
    acts = {"relu": nn.ReLU, "gelu": nn.GELU}
    if activation not in acts:
        msg = f"activation must be one of {list(acts)}, got {activation!r}"
        logger.error(msg)
        raise ValueError(msg)
    if not hidden_sizes:
        return nn.Linear(in_dim, num_tracks)
    layers: list[nn.Module] = []
    prev = in_dim
    for hidden in hidden_sizes:
        layers += [nn.Linear(prev, hidden), nn.Dropout(dropout), acts[activation]()]
        prev = hidden
    layers.append(nn.Linear(prev, num_tracks))
    return nn.Sequential(*layers)


class AlphaGenomeMPRAAdapter(BaseAdapter):
    """Adapter that turns an AlphaGenome trunk into an MPRA scalar regressor.

    Unlike :class:`AlphaGenomeAdapter` (which replaces a ``GenomeTracksHead`` and keeps
    the positional bin dimension, returning ``(B, output_bins, num_tracks)``), this
    adapter takes the AlphaGenome *encoder* embedding ``(B, C, T)``, pools it to a
    fixed-size vector, and applies a small linear/MLP head — one scalar per track,
    ``(B, 1, num_tracks)``. This matches the lentiMPRA fine-tuning recipe (encoder +
    pooling + linear head) used to reproduce the published test correlations.

    Pooling:
        ``"mean"``    global average over encoder bins -> ``(B, C)``.
        ``"flatten"`` center-crop/pad the bin axis to ``n_bins`` and flatten ->
                      ``(B, C * n_bins)`` (the paper's flatten pooling).

    Example:
        >>> from regrex.models.alphagenome import AlphaGenomeWrapper
        >>> pretrained = AlphaGenomeWrapper.from_pretrained()
        >>> adapter = AlphaGenomeMPRAAdapter(pretrained, num_tracks=1, pooling="flatten", n_bins=2)
    """

    def __init__(
        self,
        model: BaseModel,
        num_tracks: int,
        pooling: str = "flatten",
        n_bins: int = 2,
        hidden_sizes: list[int] | None = None,
        dropout: float = 0.0,
        activation: str = "relu",
        input_length: int | None = None,
        **kwargs,
    ):
        """Initialize the AlphaGenome MPRA adapter.

        Args:
            model: Pretrained :class:`~regrex.models.alphagenome.AlphaGenomeWrapper`.
            num_tracks: Number of MPRA output tracks (e.g. cell types).
            pooling: ``"mean"`` or ``"flatten"`` (see class docstring).
            n_bins: Bins kept for ``"flatten"`` pooling (ignored for ``"mean"``).
            hidden_sizes: Hidden widths for the MLP head; empty/``None`` = single linear.
            dropout: Dropout after each hidden layer.
            activation: Hidden-layer activation, ``"relu"`` or ``"gelu"``.
            input_length: Expected input length in bp. Overrides the (large) native
                AlphaGenome ``input_length`` so downstream cropping/metadata reflect the
                short MPRA construct; delegates to the base model when ``None``.
            **kwargs: Additional kwargs (ignored, for interface compatibility).
        """
        super().__init__(model, num_tracks)

        if kwargs:
            logger.debug(f"Ignoring unused kwargs for AlphaGenomeMPRAAdapter: {list(kwargs.keys())}")

        from regrex.models.alphagenome import AlphaGenomeWrapper

        if not isinstance(model, AlphaGenomeWrapper):
            msg = f"AlphaGenomeMPRAAdapter expects an AlphaGenomeWrapper instance, got {type(model).__name__}"
            logger.error(msg)
            raise ValueError(msg)
        if pooling not in ("mean", "flatten"):
            msg = f"pooling must be 'mean' or 'flatten', got {pooling!r}"
            logger.error(msg)
            raise ValueError(msg)

        if pooling == "flatten" and n_bins < 1:
            msg = f"n_bins must be >= 1 for flatten pooling, got {n_bins}"
            logger.error(msg)
            raise ValueError(msg)

        self._encoder = model.model.encoder  # AlphaGenome encoder: (B, L, 4) -> (B, C, T)
        self._pooling = pooling
        self._n_bins = n_bins
        self._input_length_override = input_length
        in_dim = ALPHAGENOME_ENCODER_DIM if pooling == "mean" else ALPHAGENOME_ENCODER_DIM * n_bins
        self.mpra_head = _build_regression_head(in_dim, hidden_sizes or [], dropout, activation, num_tracks)

        logger.info(
            f"Created AlphaGenomeMPRAAdapter: pooling='{pooling}'"
            + (f", n_bins={n_bins}" if pooling == "flatten" else "")
            + f", num_tracks={num_tracks}"
        )

    def _pool(self, trunk: torch.Tensor) -> torch.Tensor:
        """Pool encoder trunk ``(B, C, T)`` to a fixed-size ``(B, in_dim)`` vector."""
        if self._pooling == "mean":
            return trunk.mean(dim=-1)
        b, c, t = trunk.shape
        n = self._n_bins
        if t > n:
            start = (t - n) // 2
            trunk = trunk[..., start : start + n]
        elif t < n:
            left = (n - t) // 2
            trunk = nn.functional.pad(trunk, (left, n - t - left))
        return trunk.reshape(b, c * n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Training path: integer-encoded ``(B, L)`` -> ``(B, 1, num_tracks)``."""
        return self.forward_onehot(indices_to_onehot(x))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """Differentiable path: one-hot ``(B, L, 4)`` -> ``(B, 1, num_tracks)``.

        The ``forward_onehot`` path preserves gradients for design/optimization.
        """
        trunk, _ = self._encoder(x)  # (B, C, T)
        if trunk.dim() != 3:
            msg = f"Expected encoder trunk of shape (B, C, T), got {tuple(trunk.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        if trunk.size(1) != ALPHAGENOME_ENCODER_DIM:
            msg = (
                f"Expected AlphaGenome encoder channel dim C={ALPHAGENOME_ENCODER_DIM}, got C={trunk.size(1)}. "
                "If using a different checkpoint/architecture, update ALPHAGENOME_ENCODER_DIM (or derive it dynamically)."
            )
            logger.error(msg)
            raise ValueError(msg)
        features = self._pool(trunk)  # (B, in_dim)
        out = self.mpra_head(features)  # (B, num_tracks)
        return out.unsqueeze(1)  # (B, 1, num_tracks)

    @property
    def input_length(self) -> int:
        """Expected input length (MPRA construct length when overridden)."""
        if self._input_length_override is not None:
            return self._input_length_override
        return self.base_model.input_length

    @property
    def bin_size(self) -> int:
        """Always 1 — MPRA models produce a single scalar per sequence."""
        return 1

    @property
    def output_bins(self) -> int:
        """Always 1 — MPRA models produce a single scalar per sequence."""
        return 1

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """Named module groups for selective freezing.

        - ``backbone`` / ``encoder`` — the AlphaGenome encoder trunk.
        - ``head`` — the new MPRA regression head.
        """
        return {
            "backbone": ["base_model.model.encoder"],
            "encoder": ["base_model.model.encoder"],
            "head": ["mpra_head"],
        }


class DilatedCNNAdapter(BaseAdapter):
    """
    Adapter for DilatedCNN models.

    Replaces ``output_linear`` (the final ``nn.Linear`` layer) with a new
    randomly-initialized linear layer for ``num_tracks`` output tracks, while
    preserving the pretrained convolutional backbone.

    This is a thin convenience wrapper around :class:`GenericHeadAdapter` that
    hardcodes ``head_attr_name="output_linear"`` so users don't have to specify it
    in the config. It forwards ``head_factory`` to the same underlying adapter,
    so a custom replacement head (e.g. a deeper MLP classifier) is available
    through this wrapper without diverging from the generic implementation.

    Example:
        >>> from regrex.models.dilated_cnn import DilatedCNN
        >>> pretrained = DilatedCNN.from_pretrained("your-org/dilated-cnn-human")
        >>> adapter = DilatedCNNAdapter(pretrained, num_tracks=50)
    """

    def __init__(
        self,
        model: BaseModel,
        num_tracks: int,
        head_factory: Callable[[int, int], nn.Module] | None = None,
        disable_output_activation: bool = False,
        **kwargs,
    ):
        """
        Initialize DilatedCNN adapter.

        Args:
            model: Pretrained DilatedCNN model
            num_tracks: Number of output tracks for the new head
            head_factory: Optional ``(in_features, num_tracks) -> nn.Module`` callable
                          forwarded to :class:`GenericHeadAdapter`. When ``None``
                          (default), the ``output_linear`` layer is replaced by a
                          fresh ``nn.Linear`` (legacy behavior).
            disable_output_activation: Replace the base model's ``output_activation``
                with :class:`torch.nn.Identity`. Set for classification finetuning so
                the head emits raw logits (the pretrained regression model applies
                ``Softplus``, which is invalid for ``CrossEntropyLoss``/``BCEWithLogitsLoss``).
            **kwargs: Additional kwargs (ignored, for interface compatibility)
        """
        if kwargs:
            logger.debug(f"Ignoring unused kwargs for DilatedCNNAdapter: {list(kwargs.keys())}")
        super().__init__(model, num_tracks)
        if disable_output_activation:
            if not hasattr(model, "output_activation"):
                msg = "disable_output_activation=True but model has no 'output_activation' attribute"
                logger.error(msg)
                raise AttributeError(msg)
            model.output_activation = torch.nn.Identity()
            logger.info("Disabled output_activation (set to Identity) for logit outputs")
        self._inner = GenericHeadAdapter(model, num_tracks, head_attr_name="output_linear", head_factory=head_factory)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass delegates to inner GenericHeadAdapter."""
        return self._inner.forward(x)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """Forward pass with one-hot input delegates to inner GenericHeadAdapter."""
        return self._inner.forward_onehot(x, species=species)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Freezing structure for DilatedCNNAdapter.

        Delegates to :class:`GenericHeadAdapter`, which prefixes the base
        model's named groups with ``"base_model."``::

            {
                "backbone":    ["base_model.first_conv", "base_model.dil_layers"],
                "conv_blocks": ["base_model.dil_layers"],
                "head":        ["base_model.output_linear"],
            }
        """
        return self._inner.freezing_structure


def _infer_head_out_width(module: nn.Module) -> int | None:
    """Return the output width of a head module, or ``None`` if undeterminable.

    Inspects the last ``nn.Linear`` (``out_features``) or ``nn.Conv1d``
    (``out_channels``) contained in ``module``. Used to validate a custom head
    produced by a ``head_factory`` against the requested ``num_tracks``.

    Args:
        module: The head module to inspect.

    Returns:
        The output width of the terminal Linear/Conv1d layer, or ``None`` when
        no such layer is found (an exotic head whose width cannot be verified).
    """
    for layer in reversed(list(module.modules())):
        if isinstance(layer, nn.Linear):
            return layer.out_features
        if isinstance(layer, nn.Conv1d):
            return layer.out_channels
    return None


class GenericHeadAdapter(BaseAdapter):
    """
    Generic adapter that replaces the final prediction head.

    By default the replacement mirrors the old head's type (Linear or Conv1d)
    with a new output width. For classifier finetuning or other cases where the
    replacement head needs a different architecture than the pretrained
    regression head, pass ``head_factory`` to build the head explicitly.

    Example:
        >>> from regrex.models.dilated_cnn import DilatedCNN
        >>> pretrained = load_dilated_cnn_from_lightning_checkpoint("checkpoint.ckpt")
        >>> # Default: mirror the old head type
        >>> adapter = GenericHeadAdapter(pretrained, num_tracks=50, head_attr_name="output_linear")
        >>> # Custom head via factory (e.g. an MLP classifier head)
        >>> def mlp_head(in_features: int, num_tracks: int) -> nn.Module:
        ...     return nn.Sequential(nn.Linear(in_features, 128), nn.ReLU(), nn.Linear(128, num_tracks))
        >>> adapter = GenericHeadAdapter(
        ...     pretrained, num_tracks=2, head_attr_name="output_linear", head_factory=mlp_head
        ... )
    """

    def __init__(
        self,
        model: BaseModel,
        num_tracks: int,
        head_attr_name: str,
        head_factory: Callable[[int, int], nn.Module] | None = None,
    ):
        """
        Initialize generic adapter.

        Args:
            model: Pretrained model implementing BaseModel
            num_tracks: Number of output tracks for new head
            head_attr_name: Name of the attribute containing the final layer
                           (e.g. "output_linear", "head", "final_conv").
            head_factory: Optional callable ``(in_features, num_tracks) -> nn.Module``
                          that builds the replacement head. When provided, it is used
                          directly instead of mirroring the old head's type. When
                          ``None`` (default), the previous behavior is preserved.

        Raises:
            ValueError: If ``head_attr_name`` is missing, the old head type is
                unsupported, or a ``head_factory`` head's output width does not
                match ``num_tracks``.
            TypeError: If ``head_factory`` does not return an ``nn.Module``.
        """
        super().__init__(model, num_tracks)
        self._head_attr_name = head_attr_name

        # Try to find and replace the final layer
        if not hasattr(model, head_attr_name):
            raise ValueError(
                f"Model does not have attribute '{head_attr_name}'. "
                f"Available attributes: {[name for name, _ in model.named_children()]}"
            )

        old_head = getattr(model, head_attr_name)

        # Determine input features from old head
        if isinstance(old_head, nn.Linear):
            in_features = old_head.in_features
        elif isinstance(old_head, nn.Conv1d):
            in_features = old_head.in_channels
        elif isinstance(old_head, nn.Sequential):
            # Find the last Linear or Conv1d in the sequential
            for layer in reversed(list(old_head.modules())):
                if isinstance(layer, nn.Linear):
                    in_features = layer.in_features
                    break
                elif isinstance(layer, nn.Conv1d):
                    in_features = layer.in_channels
                    break
            else:
                raise ValueError(f"Could not determine input features from head: {old_head}")
        else:
            raise ValueError(f"Unsupported head type: {type(old_head)}. Use a model-specific adapter instead.")

        new_head: nn.Module
        if head_factory is not None:
            new_head = head_factory(in_features, num_tracks)
            if not isinstance(new_head, nn.Module):
                msg = f"head_factory must return an nn.Module, got {type(new_head).__name__}."
                logger.error(msg)
                raise TypeError(msg)
            out_width = _infer_head_out_width(new_head)
            if out_width is not None and out_width != num_tracks:
                msg = f"head_factory produced a head with output width {out_width}, expected num_tracks={num_tracks}."
                logger.error(msg)
                raise ValueError(msg)
        elif isinstance(old_head, nn.Conv1d):
            new_head = nn.Conv1d(
                in_features,
                num_tracks,
                kernel_size=old_head.kernel_size[0],
                stride=old_head.stride[0],
                padding=old_head.padding if isinstance(old_head.padding, str) else old_head.padding[0],
            )
        else:
            # Linear old head, or Sequential fallback: a plain Linear replacement.
            # Model-specific adapters (or head_factory) can do better for complex heads.
            new_head = nn.Linear(in_features, num_tracks)

        # Replace the head
        setattr(model, head_attr_name, new_head)

        logger.info(
            f"Created GenericHeadAdapter: replaced '{head_attr_name}' "
            f"with {type(new_head).__name__}(in={in_features}, out={num_tracks})"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass delegates to base model."""
        return self.base_model(x)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """Forward pass delegates to base model."""
        return self.base_model.forward_onehot(x, species=species)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Freezing structure for GenericHeadAdapter.

        Delegates to the wrapped base model's freezing_structure and prefixes all
        paths with "base_model." to account for the adapter wrapper.
        """
        base_structure = self.base_model.freezing_structure
        return {group: [f"base_model.{p}" for p in patterns] for group, patterns in base_structure.items()}


# Adapter Registry
def get_adapter_for_model(
    model: BaseModel,
    model_type: str,
    num_tracks: int,
    **adapter_kwargs: Any,
) -> BaseAdapter:
    """
    Factory function to create the appropriate adapter for a model.

    Args:
        model: Pretrained model implementing BaseModel interface
        model_type: Type of adapter to create:
            - "enformer": Use EnformerAdapter (wraps HeadAdapterWrapper)
            - "alphagenome": Use AlphaGenomeAdapter (replaces a GenomeTracksHead)
            - "alphagenome_mpra": Use AlphaGenomeMPRAAdapter (encoder + pooling + scalar
              regression head, output (B, 1, num_tracks))
            - "dilated_cnn": Use DilatedCNNAdapter
            - "generic": Use GenericHeadAdapter (fallback)
        num_tracks: Number of output tracks for the new head
        **adapter_kwargs: Additional kwargs passed to adapter constructor

    Returns:
        Adapter instance implementing BaseModel interface

    Example:
        >>> adapter = get_adapter_for_model(
        ...     model=pretrained_enformer,
        ...     model_type="enformer",
        ...     num_tracks=50,
        ...     post_transformer_embed=False,
        ... )
    """
    adapters = {
        "enformer": EnformerAdapter,
        "borzoi": BorzoiAdapter,
        "alphagenome": AlphaGenomeAdapter,
        "alphagenome_mpra": AlphaGenomeMPRAAdapter,
        "dilated_cnn": DilatedCNNAdapter,
        "generic": GenericHeadAdapter,
    }

    if model_type not in adapters:
        msg = f"Unknown adapter type '{model_type}'. Available types: {list(adapters.keys())}."
        logger.error(msg)
        raise ValueError(msg)

    adapter_class = adapters[model_type]
    return adapter_class(model, num_tracks, **adapter_kwargs)
