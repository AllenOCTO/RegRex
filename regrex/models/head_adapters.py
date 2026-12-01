"""
Model adapters for finetuning.

Adapters are heads that attach at a backbone's implicit `output` cut point: they wrap
a pretrained model, replace its final prediction head and keep the BaseModel interface.
A head config names the adapter class in `_target_`; the shared head builder
(`regrex.models.head_builder`) checks it against the backbone and builds it.
Model-specific adapters (e.g. EnformerAdapter wrapping
enformer_pytorch.HeadAdapterWrapper) sit next to a generic fallback for models without
custom adapters.

All adapters:
- Accept a pretrained BaseModel instance and new num_tracks
- Declare the backbone classes they accept (`accepted_backbones`)
- Replace the final prediction head with a randomly-initialized head
- Preserve all BaseModel interface properties and methods
- Handle integer-encoded input via forward() (not one-hot)
"""

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

from regrex.models.base import BaseModel, CutPoint, KernelGroup, ModelConstraints
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.models.dilated_cnn import DilatedCNN

logger = setup_logger(__name__)


class BaseAdapter(BaseModel):
    """
    Abstract base class for model adapters.

    Inherits from [`BaseModel`][regrex.models.base.BaseModel], so all
    adapters are valid `BaseModel` instances.  The full BaseModel API
    (`spec`, `output_length_bp`, `list_layers()`, `predict_on_design()`,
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

    @classmethod
    def accepted_backbones(cls) -> tuple[type[BaseModel], ...] | None:
        """Backbone classes this adapter can wrap; the default accepts any BaseModel."""
        return (BaseModel,)

    @classmethod
    def constraints_for(cls, head_params: Mapping[str, Any], cut: CutPoint | None) -> ModelConstraints | None:
        """Head-specific geometry rules; `None` keeps the backbone's own constraints.

        `head_params` are the config parameters; nested `_target_` components are not
        instantiated, so the rules can be checked before anything is built.
        """
        return None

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

    # Activation checkpointing lives in the backbone; the adapter only replaces its head. Without
    # this delegation a scoped switch such as `gradient_checkpointing_disabled()` would read the
    # BaseModel default (off) and leave the backbone checkpointing during attribution.
    @property
    def gradient_checkpointing(self) -> bool:
        """Whether the wrapped backbone checkpoints activations."""
        return self.base_model.gradient_checkpointing

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Switch activation checkpointing on the wrapped backbone; the head has none."""
        self.base_model.set_gradient_checkpointing(enabled)

    def gradient_checkpointing_state(self) -> object:
        """The wrapped backbone's snapshot, so its per-component switches round-trip."""
        return self.base_model.gradient_checkpointing_state()

    def restore_gradient_checkpointing(self, state: object) -> None:
        """Put the wrapped backbone back as :meth:`gradient_checkpointing_state` recorded it."""
        self.base_model.restore_gradient_checkpointing(state)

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


class _DelegatingAdapter(BaseAdapter):
    """Keep adapter metadata while the backbone owns both prediction entry points.

    This wrapper does not replace a readout. Construction-time operations do that;
    shared delegation forwards optional model arguments without reimplementing pooling,
    sequence conversion, or other architecture-specific prediction behavior.
    """

    @property
    def regularization_groups(self) -> Mapping[str, tuple[KernelGroup, ...]]:
        return {
            name: tuple(group.prefixed("base_model") for group in groups)
            for name, groups in self.base_model.regularization_groups.items()
        }

    @property
    def consumes_content_mask(self) -> bool:
        return self.base_model.consumes_content_mask

    def forward(self, x: torch.Tensor, content_mask: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        """Delegate integer `(B, L)` input and optional arguments to the backbone."""
        if content_mask is not None:
            kwargs["content_mask"] = content_mask
        return self.base_model(x, **kwargs)

    def forward_onehot(
        self,
        x: torch.Tensor,
        species: str | None = None,
        content_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Delegate one-hot `(B, L, 4)` input without interrupting gradients."""
        if content_mask is not None:
            kwargs["content_mask"] = content_mask
        return self.base_model.forward_onehot(x, species=species, **kwargs)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """Expose the backbone's groups under its registered module path."""
        return {
            group: [f"base_model.{path}" for path in paths]
            for group, paths in self.base_model.freezing_structure.items()
        }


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

    @classmethod
    def accepted_backbones(cls) -> tuple[type[BaseModel], ...]:
        from regrex.models.enformer import EnformerWrapper

        return (EnformerWrapper,)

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
            x: Integer-encoded sequences (B, L)

        Returns:
            Predictions (B, output_bins, C)
        """
        # Convert integer encoding to one-hot
        x_onehot = self.indices_to_onehot(x)  # (B, L, 4)

        # HeadAdapterWrapper forward returns predictions when target=None
        return self.adapted_model(x_onehot, target=None)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass with one-hot encoded input.

        Args:
            x: One-hot encoded sequences (B, L, 4)
            species: Ignored for Enformer adapter (single-species)

        Returns:
            Predictions (B, output_bins, C)
        """
        return self.adapted_model(x, target=None)

    def compute_loss(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute loss using HeadAdapterWrapper's internal loss.

        This is used by process_finetune_batch for compatibility.

        Args:
            x: One-hot encoded sequences (B, L, 4)
            target: Target values (B, output_bins, C)

        Returns:
            Scalar loss tensor
        """
        return self.adapted_model(x, target=target)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Freezing structure for EnformerAdapter.

        Paths use `base_model.model` to refer to the pretrained Enformer backbone,
        because PyTorch's `named_modules()` deduplicates shared module objects and
        the backbone is first registered under `base_model.model`.
        `adapted_model.to_tracks` is the new randomly-initialized head.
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

    @classmethod
    def accepted_backbones(cls) -> tuple[type[BaseModel], ...]:
        from regrex.models.borzoi import BorzoiWrapper

        return (BorzoiWrapper,)

    @property
    def regularization_groups(self) -> Mapping[str, tuple[KernelGroup, ...]]:
        """Select the executed backbone and replacement head as a single-head objective."""
        return {
            name: tuple(
                replace(group.prefixed("base_model"), species=None)
                for group in groups
                if group.species is None or group.species == self.species
            )
            for name, groups in self.base_model.regularization_groups.items()
        }

    def __init__(
        self,
        model: BaseModel,
        num_tracks: int,
        species: str | None = None,
        head_factory: Callable[[int, int], nn.Module] | None = None,
        **kwargs,
    ):
        """
        Initialize Borzoi adapter.

        Args:
            model: Pretrained Borzoi model (BorzoiWrapper instance)
            num_tracks: Number of output tracks for new head
            species: Species head to replace. If None, automatically selects:
                     - "human" if available, otherwise first available species
            head_factory: Optional `(in_features, num_tracks) -> nn.Module` callable
                          that builds the replacement head. Borzoi's head operates in
                          conv format `(B, C, L)`, so a custom head must be channel-wise
                          (Conv1d-like), not a `Linear` over flattened features. When
                          `None` (default), the pretrained ``Conv1d(in_channels,
                          num_tracks, kernel_size=1)`` head is mirrored.
            **kwargs: Additional kwargs (ignored, for compatibility with other adapters)

        Raises:
            TypeError: If `head_factory` does not return an `nn.Module`.
            ValueError: If the model lacks Borzoi head structure, the requested
                `species` is unavailable, or a `head_factory` head's output width
                does not match `num_tracks`.
        """
        super().__init__(model, num_tracks)

        # Warn about unused kwargs (e.g., post_transformer_embed from Enformer configs).
        # head_factory is an explicit parameter, so these kwargs never contain it.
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

        # Replace the head with a new randomly initialized one.
        # Borzoi heads are Conv1d(1920, num_tracks, 1); a custom head_factory head must
        # likewise be channel-wise (operates on conv-format (B, C, L)).
        old_head = cast(nn.Conv1d, borzoi_heads[species])
        in_channels: int = old_head.in_channels  # Should be 1920

        new_head = build_replacement_head(
            in_channels,
            num_tracks,
            default_factory=lambda: nn.Conv1d(in_channels=in_channels, out_channels=num_tracks, kernel_size=1),
            head_factory=head_factory,
        )

        # Replace the head in the ModuleDict
        borzoi_heads[species] = new_head

        # Store reference to the model
        self.adapted_model = model

        logger.info(
            f"Created BorzoiAdapter for species '{species}' with {num_tracks} output tracks "
            f"(in_channels={in_channels}, head={type(new_head).__name__})"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with integer-encoded input.

        Args:
            x: Integer-encoded sequences (B, L)

        Returns:
            Predictions (B, output_bins, C)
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
            x: One-hot encoded sequences (B, L, 4)
            species: Ignored - uses the species set during initialization

        Returns:
            Predictions (B, output_bins, C)
        """
        # Use the species that was set during initialization
        return self.adapted_model.forward_onehot(x, species=self.species)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Freezing structure for BorzoiAdapter.

        Paths use `base_model.model` because `adapted_model` and `base_model` are
        the same BorzoiWrapper object; PyTorch's `named_modules()` only registers it
        under the first-encountered name (`base_model`).

        - `base_model.model` — full Borzoi backbone (for coarse-grained freezing)
        - `base_model.model.conv_dna`, `base_model.model.res_tower` — convolutional tower
        - `base_model.model.transformer` — transformer
        - `base_model.model._heads.{species}` — the replaced output head
        """
        return {
            "backbone": ["base_model.model"],
            "conv_tower": ["base_model.model.conv_dna", "base_model.model.res_tower"],
            "transformer": ["base_model.model.transformer"],
            "head": [f"base_model.model._heads.{self.species}"],
        }


class AlphaGenomeAdapter(BaseAdapter):
    """
    Adapter for AlphaGenome genomic-track finetuning.

    Replaces the target-modality head with a fresh
    `GenomeTracksHead` for `num_tracks` and runs the
    full pretrained backbone (encoder + transformer tower + embedders), returning binned
    `(B, output_bins, C)`. The backbone can be frozen via `apply_freezing_config()`.

    Scalar (e.g. MPRA) readouts attach a
    `ScalarReadoutHead` at the AlphaGenome
    `encoder` cut point through `regrex.models.head_builder` instead.

    Example:
        >>> from regrex.models.alphagenome import AlphaGenomeWrapper
        >>> pretrained = AlphaGenomeWrapper.from_pretrained()
        >>> tracks = AlphaGenomeAdapter(pretrained, num_tracks=50, modality="atac")
    """

    @classmethod
    def accepted_backbones(cls) -> tuple[type[BaseModel], ...]:
        from regrex.models.alphagenome import AlphaGenomeWrapper

        return (AlphaGenomeWrapper,)

    def __init__(
        self,
        model: BaseModel,
        num_tracks: int,
        modality: str = "atac",
        primary_resolution: int = 128,
    ):
        """
        Initialize AlphaGenome adapter.

        Args:
            model: Pretrained `AlphaGenomeWrapper`.
            num_tracks: Number of output tracks for the new head.
            modality: Assay modality whose head to replace
                (`"atac"` | `"dnase"` | `"rna_seq"` | `"procap"` |
                `"cage"` | `"chip_tf"` | `"chip_histone"`).
            primary_resolution: Output resolution in bp (1 or 128).
        """
        super().__init__(model, num_tracks)

        from alphagenome_pytorch import AlphaGenome
        from alphagenome_pytorch.heads import GenomeTracksHead

        from regrex.models.alphagenome import AlphaGenomeWrapper

        if not isinstance(model, AlphaGenomeWrapper):
            raise ValueError(f"AlphaGenomeAdapter expects an AlphaGenomeWrapper instance, got {type(model).__name__}")

        ag_model = cast(AlphaGenome, model.model)  # the underlying alphagenome_pytorch.AlphaGenome

        available_modalities = list(ag_model.heads.keys())
        if modality not in ag_model.heads:
            raise ValueError(f"Modality '{modality}' not found in AlphaGenome heads. Available: {available_modalities}")

        existing_head = ag_model.heads[modality]
        if primary_resolution not in existing_head.resolutions:
            raise ValueError(
                f"Resolution {primary_resolution} not supported by modality '{modality}'. "
                f"Available resolutions: {existing_head.resolutions}"
            )

        # in_channels=None lets GenomeTracksHead use AlphaGenome's canonical dims
        # (3072 for 128 bp, TRUNK_DIM for 1 bp); num_organisms keeps organism indexing.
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
            f"Created AlphaGenomeAdapter (tracks): modality='{modality}', "
            f"resolution={primary_resolution}bp, num_tracks={num_tracks}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with integer-encoded input.

        Args:
            x: Integer-encoded `(B, L)` sequence.

        Returns:
            `(B, output_bins, C)` predictions.
        """
        return self.adapted_model.forward(x)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass with one-hot input.

        Args:
            x: One-hot `(B, L, 4)` sequence.
            species: Unused; organism is fixed at wrapper construction time.

        Returns:
            `(B, output_bins, C)` predictions; gradients are preserved.
        """
        return self.adapted_model.forward_onehot(x, species=species)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Named module groups for selective freezing.

        Because `base_model` is registered under `base_model` in
        `named_modules()`, all backbone paths are prefixed accordingly.

        - `backbone` — entire AlphaGenome model.
        - `encoder` — CNN sequence encoder.
        - `transformer` — transformer tower.
        - `embedders` — output embedders and decoder (upstream of heads).
        - `head` — the replaced prediction head for the target modality.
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


class DilatedCNNAdapter(_DelegatingAdapter):
    """
    Adapter for DilatedCNN models.

    Replaces `output_linear` (the final `nn.Linear` layer) with a new
    randomly-initialized linear layer for `num_tracks` output tracks, while
    preserving the pretrained convolutional backbone.

    Readout replacement happens only at construction, using the same helper as
    `GenericHeadAdapter` with `head_attr_name="output_linear"`. Both adapters
    inherit their prediction entry points from one delegating wrapper; DilatedCNN
    itself owns sequence conversion, pooling, and content-mask handling. The adapter
    and its registered module paths remain for checkpoint compatibility.

    Example:
        >>> from regrex.models.dilated_cnn import DilatedCNN
        >>> pretrained = DilatedCNN.from_pretrained("your-org/dilated-cnn-human")
        >>> adapter = DilatedCNNAdapter(pretrained, num_tracks=50)
    """

    base_model: "DilatedCNN"

    @classmethod
    def accepted_backbones(cls) -> tuple[type[BaseModel], ...]:
        from regrex.models.dilated_cnn import DilatedCNN

        return (DilatedCNN,)

    def __init__(
        self,
        model: "DilatedCNN",
        num_tracks: int,
        head_factory: Callable[[int, int], nn.Module] | None = None,
        disable_output_activation: bool = False,
        dense_bias: bool = True,
        **kwargs,
    ):
        """
        Initialize DilatedCNN adapter.

        Args:
            model: Pretrained DilatedCNN model
            num_tracks: Number of output tracks for the new head
            head_factory: Optional `(in_features, num_tracks) -> nn.Module` callable
                          used by the shared readout replacement helper. When `None`
                          (default), the `output_linear` layer is replaced by a
                          fresh `nn.Linear` (legacy behavior).
            disable_output_activation: Replace the base model's `output_activation`
                with `torch.nn.Identity`. Set for classification finetuning so
                the head emits raw logits (the pretrained regression model applies
                `Softplus`, which is invalid for `CrossEntropyLoss`/`BCEWithLogitsLoss`).
            dense_bias: Whether the default replacement `nn.Linear` has a bias, as in
                `DilatedCNN(dense_bias=...)`. `False` with a `head_factory` raises.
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
        if not dense_bias:
            if head_factory is not None:
                msg = "dense_bias=False configures the default linear head; a head_factory builds its own head."
                logger.error(msg)
                raise ValueError(msg)
            head_factory = _unbiased_linear
        _replace_prediction_head(model, num_tracks, "output_linear", head_factory)
        # Preserve _inner.base_model.* checkpoint keys as aliases of the same backbone.
        # This wrapper neither replaces another head nor participates in prediction.
        self._inner = _DelegatingAdapter(model, num_tracks)


def _unbiased_linear(in_features: int, num_tracks: int) -> nn.Linear:
    return nn.Linear(in_features, num_tracks, bias=False)


def dilated_cnn_with_linear_output(model: BaseModel, *, action: str) -> "DilatedCNN":
    """Return the DilatedCNN whose linear `output_linear` *model* exposes, or raise.

    Supported: a bare [`DilatedCNN`][regrex.models.dilated_cnn.DilatedCNN] and a
    `DilatedCNNAdapter` over one, both with a plain `nn.Linear` readout. Any
    other architecture, wrapper or readout (for example an MLP from a `head_factory`)
    raises `ValueError`: *action* ("select outputs of", "replace the head of") names
    the operation in the message. The returned backbone is the one inside *model*, not
    a copy.
    """
    from regrex.models.dilated_cnn import DilatedCNN

    backbone = model.base_model if isinstance(model, DilatedCNNAdapter) else model
    if not isinstance(backbone, DilatedCNN):
        msg = (
            f"Cannot {action} a {type(model).__name__}: only a DilatedCNN or a DilatedCNNAdapter over one is "
            "supported. Use the checkpoint as it is (no head, no output_tracks) or a supported architecture."
        )
        logger.error(msg)
        raise ValueError(msg)
    if type(backbone.output_linear) is not nn.Linear:
        msg = (
            f"Cannot {action} this DilatedCNN: its output layer is a {type(backbone.output_linear).__name__}, "
            "not a plain nn.Linear. Only a linear readout is supported."
        )
        logger.error(msg)
        raise ValueError(msg)
    return backbone


# Activations applied to each output independently, with no per-output parameters: selecting
# rows before them equals selecting outputs after them. Matched by exact type.
_ELEMENTWISE_ACTIVATIONS: tuple[type[nn.Module], ...] = (
    nn.Identity,
    nn.Softplus,
    nn.Sigmoid,
    nn.LogSigmoid,
    nn.Tanh,
    nn.ReLU,
    nn.ReLU6,
    nn.LeakyReLU,
    nn.ELU,
    nn.CELU,
    nn.SELU,
    nn.GELU,
    nn.SiLU,
    nn.Mish,
    nn.Softsign,
    nn.Hardtanh,
    nn.Hardsigmoid,
    nn.Hardswish,
)


def dilated_cnn_output_rows(model: BaseModel, names: Sequence[str]) -> list[int]:
    """Return the `output_linear` rows of the saved outputs called *names*, in that order.

    Rows are found by the checkpoint's own track names, never by position or size.
    Selecting rows must not change the kept outputs, so the output activation must act
    on each output independently (`_ELEMENTWISE_ACTIVATIONS` or none); an activation
    that couples outputs (`Softmax`) or has per-output parameters (`PReLU`) is rejected.
    Nothing is modified.

    Args:
        model: A DilatedCNN, or DilatedCNNAdapter over one, with a plain linear readout.
        names: Distinct requested track names, in the wanted output order.

    Raises:
        ValueError: Unsupported architecture, readout or activation; missing, duplicated
            or multi-species saved track names; names the checkpoint does not have; or
            repeated requested names.
    """
    backbone = dilated_cnn_with_linear_output(model, action="select outputs of")
    activation = backbone.output_activation
    if activation is not None and type(activation) not in _ELEMENTWISE_ACTIVATIONS:
        msg = (
            f"Cannot select outputs: the output activation {type(activation).__name__} may combine outputs, so "
            "the kept outputs would change. Only element-wise activations "
            f"({', '.join(cls.__name__ for cls in _ELEMENTWISE_ACTIVATIONS)}) or none are supported; "
            'use head="dilated_cnn_logits" to train new outputs instead.'
        )
        logger.error(msg)
        raise ValueError(msg)
    saved = model._target_names if isinstance(model, DilatedCNNAdapter) else model.target_names
    out_features = backbone.output_linear.out_features
    if not isinstance(saved, list) or len(saved) != out_features:
        msg = (
            f"Cannot select outputs: the checkpoint stores no track names for its {out_features} outputs "
            f"(got {saved if not isinstance(saved, list) else len(saved)}), so no row can be identified. "
            "Use a checkpoint saved with target_names."
        )
        logger.error(msg)
        raise ValueError(msg)
    if len(set(saved)) != len(saved):
        duplicated = sorted({name for name in saved if saved.count(name) > 1})
        msg = f"Cannot select outputs: the checkpoint's track names repeat {duplicated}, so rows are ambiguous."
        logger.error(msg)
        raise ValueError(msg)
    if len(set(names)) != len(names):
        msg = f"output_tracks must be distinct, got {list(names)}."
        logger.error(msg)
        raise ValueError(msg)
    missing = [name for name in names if name not in saved]
    if missing:
        msg = f"output_tracks {missing} are not outputs of the checkpoint; it has {list(saved)[:20]}."
        logger.error(msg)
        raise ValueError(msg)
    return [saved.index(name) for name in names]


def _infer_head_out_width(module: nn.Module) -> int | None:
    """Return the output width of a head module, or `None` if undeterminable.

    Inspects the last `nn.Linear` (`out_features`) or `nn.Conv1d`
    (`out_channels`) contained in `module`. Used to validate a custom head
    produced by a `head_factory` against the requested `num_tracks`.

    Args:
        module: The head module to inspect.

    Returns:
        The output width of the terminal Linear/Conv1d layer, or `None` when
        no such layer is found (an exotic head whose width cannot be verified).
    """
    for layer in reversed(list(module.modules())):
        if isinstance(layer, nn.Linear):
            return layer.out_features
        if isinstance(layer, nn.Conv1d):
            return layer.out_channels
    return None


def build_replacement_head(
    in_features: int,
    num_tracks: int,
    default_factory: Callable[[], nn.Module],
    head_factory: Callable[[int, int], nn.Module] | None = None,
) -> nn.Module:
    """Build a replacement prediction head, honoring an optional custom factory.

    Shared by the adapters so the `head_factory` contract (build, type-check, and
    output-width validation) lives in one place rather than being reimplemented per
    adapter.

    When `head_factory` is given it is called as ``head_factory(in_features,
    num_tracks)` and validated. When `None`, `default_factory`` builds the head
    (each adapter's mirror-the-old-head behavior).

    Args:
        in_features: Input width passed to `head_factory` — channels for a Conv1d
            head, in-features for a Linear head.
        num_tracks: Required output width `C` of the new head.
        default_factory: Zero-arg callable building the default head when no
            `head_factory` is supplied.
        head_factory: Optional `(in_features, num_tracks) -> nn.Module` builder.

    Returns:
        The replacement head module.

    Raises:
        TypeError: If `head_factory` does not return an `nn.Module`.
        ValueError: If the `head_factory` head's terminal Linear/Conv1d output width
            is determinable and does not equal `num_tracks`.
    """
    if head_factory is None:
        return default_factory()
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
    return new_head


def _replace_prediction_head(
    model: BaseModel,
    num_tracks: int,
    head_attr_name: str,
    head_factory: Callable[[int, int], nn.Module] | None = None,
) -> None:
    """Replace a model's readout in place at construction, without wrapping the model.

    Mirror a Linear/Conv1d readout by default, or use `head_factory`. Prediction
    execution remains the model's responsibility; no forwarding methods are changed.
    """
    if not hasattr(model, head_attr_name):
        msg = (
            f"Model does not have attribute '{head_attr_name}'. "
            f"Available attributes: {[name for name, _ in model.named_children()]}"
        )
        logger.error(msg)
        raise ValueError(msg)

    old_head = getattr(model, head_attr_name)
    if isinstance(old_head, nn.Linear):
        in_features = old_head.in_features
    elif isinstance(old_head, nn.Conv1d):
        in_features = old_head.in_channels
    elif isinstance(old_head, nn.Sequential):
        # Keep the existing Sequential fallback; custom heads can use head_factory.
        for layer in reversed(list(old_head.modules())):
            if isinstance(layer, nn.Linear):
                in_features = layer.in_features
                break
            elif isinstance(layer, nn.Conv1d):
                in_features = layer.in_channels
                break
        else:
            msg = f"Could not determine input features from head: {old_head}"
            logger.error(msg)
            raise ValueError(msg)
    else:
        msg = f"Unsupported head type: {type(old_head)}. Use a model-specific adapter instead."
        logger.error(msg)
        raise ValueError(msg)

    def _default_head() -> nn.Module:
        if isinstance(old_head, nn.Conv1d):
            return nn.Conv1d(
                in_features,
                num_tracks,
                kernel_size=old_head.kernel_size[0],
                stride=old_head.stride[0],
                padding=old_head.padding if isinstance(old_head.padding, str) else old_head.padding[0],
            )
        return nn.Linear(in_features, num_tracks)

    new_head = build_replacement_head(in_features, num_tracks, _default_head, head_factory)
    setattr(model, head_attr_name, new_head)
    logger.info(f"Replaced '{head_attr_name}' with {type(new_head).__name__}(in={in_features}, out={num_tracks})")


class GenericHeadAdapter(_DelegatingAdapter):
    """
    Generic adapter that replaces the final prediction head.

    By default the replacement mirrors the old head's type (Linear or Conv1d)
    with a new output width. For classifier finetuning or other cases where the
    replacement head needs a different architecture than the pretrained
    regression head, pass `head_factory` to build the head explicitly.
    Replacement is a construction-time operation; prediction entry points and
    content-mask support are inherited from the shared delegating wrapper.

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
            head_factory: Optional callable `(in_features, num_tracks) -> nn.Module`
                          that builds the replacement head. When provided, it is used
                          directly instead of mirroring the old head's type. When
                          `None` (default), the replacement mirrors the old head.

        Raises:
            ValueError: If `head_attr_name` is missing, the old head type is
                unsupported, or a `head_factory` head's output width does not
                match `num_tracks`.
            TypeError: If `head_factory` does not return an `nn.Module`.
        """
        super().__init__(model, num_tracks)
        self._head_attr_name = head_attr_name
        _replace_prediction_head(model, num_tracks, head_attr_name, head_factory)
