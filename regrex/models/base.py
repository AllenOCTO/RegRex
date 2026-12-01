"""
Base model interface for all sequence-to-function models.

All models in regrex must implement this protocol to ensure
compatibility with training, inference, generation, and finetuning pipelines.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
import torch.nn as nn

from regrex.models import tracks as track_helpers
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.utils.fill_strategies import FillConfig

logger = setup_logger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Architecture geometry required by data containers and compatibility checks.

    Parameters
    ----------
    input_length
        Expected input sequence length in base pairs.
    bin_size
        Base pairs per output bin. 1 for scalar/GAP models.
    """

    input_length: int
    bin_size: int


OutputGeometry = Literal["scalar", "profile"]
_OUTPUT_GEOMETRIES: tuple[OutputGeometry, ...] = ("scalar", "profile")


def model_output_geometry(model: nn.Module) -> OutputGeometry | None:
    """Resolve live output geometry through adapters, never from the number of bins."""
    return resolve_output_geometry(model)[0]


def resolve_output_geometry(model: nn.Module) -> tuple[OutputGeometry | None, str]:
    """Return live geometry and its existing API provenance (module or constraints)."""
    from regrex.models.head_adapters import BaseAdapter
    from regrex.models.head_builder import AttachedHeadModel

    while isinstance(model, BaseAdapter):
        if isinstance(model, AttachedHeadModel):
            return "scalar", "module"
        model = model.base_model
    constraints = getattr(model, "constraints", None)
    return (None, "unresolved") if constraints is None else (constraints.output_geometry, "constraints")


def raise_constraint_violations(subject: str, problems: list[str]) -> None:
    """Raise one `ValueError` listing every geometry problem found for `subject`.

    Args:
        subject: What was checked, e.g. `"AlphaGenomeWrapper at 'encoder'"`.
        problems: Violation messages, each naming the rule and its fix. Empty = valid.

    Raises:
        ValueError: If `problems` is non-empty.
    """
    if not problems:
        return
    msg = f"Invalid geometry for {subject}:\n" + "\n".join(f"  - {problem}" for problem in problems)
    logger.error(msg)
    raise ValueError(msg)


@dataclass(frozen=True)
class ModelConstraints:
    """Geometry rules an architecture (or a cut point, or a head) imposes.

    Only rules verified against the architecture are declared; an undeclared rule is not
    checked. Subclass and extend `violations()` for unusual rules.

    Parameters
    ----------
    output_geometry
        `"scalar"` (one output bin) or `"profile"` (binned output whose bins must fit
        in the input: `output_bins <= input_length // bin_size`).
    bin_size
        Bin size fixed by the architecture, or `None` when it is configurable.
    min_input_length
        Smallest input length in bp the architecture can process, or `None`.
    input_length_multiple
        Required divisor of the input length in bp, or `None`.
    """

    output_geometry: OutputGeometry
    bin_size: int | None = None
    min_input_length: int | None = None
    input_length_multiple: int | None = None

    def __post_init__(self) -> None:
        if self.output_geometry not in _OUTPUT_GEOMETRIES:
            msg = f"output_geometry must be one of {_OUTPUT_GEOMETRIES}, got {self.output_geometry!r}."
            logger.error(msg)
            raise ValueError(msg)
        for name in ("bin_size", "min_input_length", "input_length_multiple"):
            value = getattr(self, name)
            if value is not None and value < 1:
                msg = f"ModelConstraints.{name} must be a positive integer or None, got {value}."
                logger.error(msg)
                raise ValueError(msg)

    def violations(self, *, input_length: int, bin_size: int, output_bins: int | None) -> list[str]:
        """Return every violated rule for this geometry, each with its fix.

        Args:
            input_length: Input length in bp.
            bin_size: Base pairs per output bin.
            output_bins: Number of output bins, or `None` when the bin count is derived
                from `input_length` (a cut point) and so needs no output-bin rules.

        Returns:
            Violation messages; empty when the geometry is valid.
        """
        problems = []
        if input_length < 1:
            problems.append(f"input_length must be positive, got {input_length}.")
        if self.min_input_length is not None and input_length < self.min_input_length:
            problems.append(
                f"input_length={input_length} bp is below the architectural minimum "
                f"{self.min_input_length} bp; use an input of at least {self.min_input_length} bp."
            )
        if self.input_length_multiple is not None and input_length % self.input_length_multiple:
            problems.append(f"input_length={input_length} bp must be a multiple of {self.input_length_multiple} bp.")
        if self.bin_size is not None and bin_size != self.bin_size:
            problems.append(
                f"bin_size={bin_size} is fixed at {self.bin_size} by the architecture; set bin_size={self.bin_size}."
            )
        if output_bins is not None:
            if self.output_geometry == "profile" and bin_size > 0 and input_length % bin_size:
                # A cropped binned output is defined on whole input bins; a partial trailing bin
                # is handled model-specifically (Enformer pads it to a bin), so no shared grid
                # exists for it. Cut points (output_bins=None) derive their bins by ceil instead.
                problems.append(
                    f"input_length={input_length} bp is not a multiple of bin_size={bin_size}: a profile model "
                    "crops its output on the bin grid, so the input must cover whole bins; use a multiple of "
                    "bin_size."
                )
            if self.output_geometry == "scalar" and output_bins != 1:
                problems.append(f"output_bins={output_bins} must be 1 for a scalar output; set output_bins=1.")
            if self.output_geometry == "profile" and bin_size > 0 and output_bins > input_length // bin_size:
                problems.append(
                    f"output_bins={output_bins} exceeds input_length // bin_size = {input_length // bin_size} "
                    f"({input_length} bp in {bin_size} bp bins); lower output_bins or use a longer input."
                )
        return problems

    def check(self, *, input_length: int, bin_size: int, output_bins: int | None, subject: str = "model") -> None:
        """Raise one `ValueError` listing every violated rule (see `violations()`)."""
        raise_constraint_violations(
            subject, self.violations(input_length=input_length, bin_size=bin_size, output_bins=output_bins)
        )


@dataclass(frozen=True)
class KernelGroup:
    """Select kernels by module path, with optional species ownership.

    Paths and excluded subtrees are relative to the declaring model. Only `weight`
    parameters of the specified module types participate; biases and normalization do not.
    """

    paths: tuple[str, ...]
    module_types: tuple[type[nn.Module], ...] = (nn.Conv1d, nn.Linear)
    exclude: tuple[str, ...] = ()
    species: str | None = None

    def prefixed(self, prefix: str) -> "KernelGroup":
        """Rebase a declaration when its model is wrapped without registering aliases."""
        return replace(
            self,
            paths=tuple(f"{prefix}.{path}" if path else prefix for path in self.paths),
            exclude=tuple(f"{prefix}.{path}" if path else prefix for path in self.exclude),
        )


@dataclass(frozen=True)
class CutPoint:
    """A named point inside a backbone where a new head can attach.

    `BaseModel.embed()` returns the representation at the cut point as
    `(B, input_bins, channels)` with `input_bins = ceil(input_length / bin_size)`.
    The implicit `"output"` point (the whole model) is not declared here.

    Parameters
    ----------
    bin_size
        Base pairs per bin of the cut-point representation.
    channels
        Channel width of the cut-point representation.
    constraints
        Input rules that apply when a head attaches here, instead of the backbone's
        full-model constraints; `None` declares none.
    freezing
        Freezing groups (group name -> backbone module paths) for a model whose head
        attaches here; the attached model adds its own `"head"` group.
    regularization_groups
        Kernel groups executed up to this cut, relative to the backbone. `None`
        means L2 is unsupported at this cut; an empty mapping explicitly selects only
        the replacement readout.
    """

    bin_size: int
    channels: int
    constraints: ModelConstraints | None = None
    freezing: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    regularization_groups: Mapping[str, tuple[KernelGroup, ...]] | None = None

    def __post_init__(self) -> None:
        # Store a read-only copy so later edits to the caller's mapping cannot change it.
        frozen = MappingProxyType({group: tuple(paths) for group, paths in self.freezing.items()})
        object.__setattr__(self, "freezing", frozen)
        if self.regularization_groups is not None:
            object.__setattr__(
                self,
                "regularization_groups",
                MappingProxyType({name: tuple(groups) for name, groups in self.regularization_groups.items()}),
            )

    def input_bins(self, input_length: int) -> int:
        """Number of bins the cut point produces for `input_length` bp (ceil)."""
        return -(-input_length // self.bin_size)


class BaseModel(ABC, nn.Module):
    """
    Abstract base class for sequence-to-function models.

    All models must expose two forward paths and a set of properties:

    Forward paths
    -------------
    `forward(x)`
        Training path. Takes integer-encoded `(B, L)` input.
        Non-differentiable w.r.t. input (integers have no gradient).

    `forward_onehot(x)`
        Design/generation path. Takes channels-last one-hot `(B, L, 4)`
        input.  **Must** preserve gradient flow so that gradient-based
        design methods (e.g. Ledidi) can optimise through the model.
        This is abstract — every subclass must implement it.

    Properties
    ----------
    - `target_names`: list of output track names
    - `input_length`: expected input sequence length in bp
    - `bin_size`: base pairs per output bin (1 for scalar/GAP models)
    - `output_bins`: number of output bins (1 for scalar/GAP models)

    Input convention
    ----------------
    Integer-encoded sequences: shape `(B, L)`, values in `{0,1,2,3}`
    for A,C,G,T.  `4` = N, `-1` = padding.
    Models convert to one-hot internally using
    [`indices_to_onehot()`][regrex.utils.sequence_encoding.indices_to_onehot].

    One-hot sequences: shape `(B, L, 4)` channels-last.
    Encoding follows `sequence_encoding`
    constants (`ONEHOT_N`, `ONEHOT_PAD`).

    Output convention
    -----------------
    Predictions of shape `(B, output_bins, C)`.
    For scalar models (e.g., GAP pooling), `output_bins=1`.

    Geometry declarations
    ---------------------
    `constraints` (default `None`: no pre-build checks) declares the verified
    geometry rules of the whole model. `cut_points` names the points where a new
    head can attach; `embed()` returns the representation at one of them.
    """

    constraints: ClassVar[ModelConstraints | None] = None
    cut_points: ClassVar[Mapping[str, CutPoint]] = MappingProxyType({})
    #: The run metadata block of the checkpoint this module was loaded from (resolved run config
    #: and provenance; see :mod:`regrex.training.run_metadata`). Checkpoint loaders set it;
    #: ``None`` for a built or borrowed module and for checkpoints written without it.
    run_metadata: Mapping[str, Any] | None = None
    #: The load record of the published pretrained artifact this module was built from: artifact
    #: and dependency identity, the heads whose saved tensors were verified (with their digests)
    #: and the audit outcome. Only a verified native-weight loader sets it (see
    #: :func:`regrex.models._borzoi_loading.load_verified_borzoi`); it describes the weights at
    #: load time, not edits made since; :func:`regrex.training.run_metadata.pretrained_starts`
    #: checks it against the live tensors when a run starts. ``None`` for built and borrowed
    #: modules; checkpoint loaders and ``adopt_checkpoint`` clear it.
    pretrained_load: Mapping[str, Any] | None = None

    @property
    def regularization_groups(self) -> Mapping[str, tuple[KernelGroup, ...]]:
        """Declare eligible kernel groups; undeclared models support only disabled L2."""
        return {}

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass (training path).

        Parameters
        ----------
        x
            Integer-encoded sequence tensor of shape `(B, L)`.

        Returns
        -------
        Predictions of shape `(B, output_bins, C)`.
        """
        ...

    @abstractmethod
    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass on one-hot input (design/generation path).

        This is the differentiable path used by gradient-based sequence
        design methods (e.g. Ledidi).  Unlike `forward()`, this accepts
        a float one-hot tensor so that gradients flow back to the input.

        Every subclass **must** implement this.

        Parameters
        ----------
        x
            One-hot encoded sequence, channels-last: `(B, L, 4)`.
            Encoding must follow `sequence_encoding`
            conventions.
        species
            For multi-species models, which species head to use.
            Single-species models should accept and ignore this parameter.

        Returns
        -------
        Model predictions: `(B, output_bins, C)`.
        """
        ...

    @property
    @abstractmethod
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Names of output tracks.

        Returns a flat list for single-species models or a
        `{species: [names]}` dict for multi-species models.
        """
        ...

    @property
    @abstractmethod
    def input_length(self) -> int:
        """Expected input sequence length in base pairs."""
        ...

    @property
    @abstractmethod
    def bin_size(self) -> int:
        """Base pairs per output bin. 1 for scalar/GAP models."""
        ...

    @property
    @abstractmethod
    def output_bins(self) -> int:
        """Number of output bins. 1 for scalar/GAP models."""
        ...

    @property
    def num_tracks(self) -> int | dict[str, int]:
        """Number of output tracks.

        Returns an int for single-species models or a
        `{species: count}` dict for multi-species models.
        """
        names = self.target_names
        if isinstance(names, dict):
            return {sp: len(v) for sp, v in names.items()}
        return len(names)

    def track_names_for_species(self, species: str | None = None) -> list[str]:
        """Return output track names for the selected species as a fresh list.

        Multi-species models require a known species, otherwise `ValueError`
        is raised. Single-species models accept and ignore `species`.
        """
        return track_helpers.track_names_for_species(self.target_names, species)

    def resolve_tracks(
        self,
        tracks: str | int | Sequence[str | int],
        species: str | None = None,
    ) -> tuple[list[int], list[str]]:
        """Return exact track indices and names in the requested order.

        Mixed names/indices, repetitions, and empty sequences are allowed;
        explicit-selection and uniqueness policies belong to the caller.
        Unknown names raise `KeyError`, non-integer indices (including bools)
        raise `TypeError`, and out-of-range indices raise `IndexError`.
        Species validation follows `track_names_for_species()`.
        """
        return track_helpers.resolve_tracks(tracks, self.track_names_for_species(species))

    def validate_track_indices(self, indices: Sequence[int], species: str | None = None) -> list[int]:
        """Validate indices for a species and return them in order, with repeats.

        Non-integers (including bools) raise `TypeError`; indices outside
        `[0, C)` raise `IndexError`. Species validation follows
        `track_names_for_species()`. Every validation error is logged.
        """
        return track_helpers.validate_track_indices(indices, len(self.track_names_for_species(species)))

    @property
    def consumes_content_mask(self) -> bool:
        """Whether the forward paths accept and use a sequence `content_mask`.

        Default `False`: the model ignores content masks and its `forward` /
        `forward_onehot` take only the sequence. Length-pooling models (e.g.
        [`DilatedCNN`][regrex.models.dilated_cnn.DilatedCNN]) override this to `True` and
        accept an optional `content_mask` of shape `(B, L)` (`True` = real
        content) so that padding positions are excluded from global pooling. Batch
        processors pass the resolved mask only to models that consume it.
        """
        return False

    @property
    def output_length_bp(self) -> int:
        """Output region length in base pairs."""
        return self.output_bins * self.bin_size

    @classmethod
    def geometry_constraints(cls, config: Mapping[str, Any]) -> ModelConstraints | None:
        """Return the geometry rules a model built from resolved model *config* must satisfy.

        Read from the config alone, so declarations can be checked without building.
        Defaults to the class `constraints`; architectures override it for rules that
        depend on configured hyperparameters, such as a receptive-field minimum.
        """
        del config
        return cls.constraints

    @property
    def min_input_length(self) -> int:
        """Architectural minimum context in base pairs.

        The smallest input window the architecture can process. Used by
        `predict_on_design()` to fail loudly when a model is configured with a
        window below its floor. Read from `constraints.min_input_length`; without a
        declared minimum it is one output bin.
        """
        constraints = type(self).constraints
        if constraints is not None and constraints.min_input_length is not None:
            return constraints.min_input_length
        return self.bin_size

    def embed(self, x: torch.Tensor, at: str) -> torch.Tensor:
        """Return the differentiable representation at cut point `at`.

        Parameters
        ----------
        x
            One-hot sequence, channels-last: `(B, L, 4)`.
        at
            Name of a declared cut point (see `cut_points`).

        Returns
        -------
        Representation of shape `(B, input_bins, channels)` with
        `input_bins = ceil(L / cut.bin_size)`.

        Raises
        ------
        ValueError
            If the model does not declare the cut point `at`.
        """
        msg = (
            f"{type(self).__name__} declares no cut point {at!r}; declared cut points: {tuple(type(self).cut_points)}."
        )
        logger.error(msg)
        raise ValueError(msg)

    @property
    def spec(self) -> ModelSpec:
        """Architecture geometry spec for data container construction."""
        return ModelSpec(input_length=self.input_length, bin_size=self.bin_size)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Named groups of modules for selective freezing during finetuning.

        Returns a dict mapping group names to lists of module path patterns.
        Patterns can be exact attribute paths (e.g., "conv_tower.blocks")
        or regex patterns matching module names.

        This is optional; models without freezing_structure defined will
        require explicit freezing_structure to be passed to freezing utilities.

        Example for a CNN model:

            {
                "backbone": ["conv_tower"],
                "conv_blocks": ["conv_tower.conv_blocks"],
                "head": ["final_conv", "classifier"],
            }

        Example for Enformer:

            {
                "backbone": ["model"],
                "conv_tower": ["model.conv_tower"],
                "transformer": ["model.transformer"],
                "head": ["model._heads"],
            }

        Returns:
            Dict mapping group names to module path patterns.
            Default implementation returns empty dict (no groups defined).
        """
        return {}

    def list_layers(self) -> list[str]:
        """Return the names of all submodules that can be hooked.

        Returns
        -------
        Sorted list of fully-qualified module names (e.g.
        `"model.transformer"`).
        """
        return sorted(name for name, _ in self.named_modules() if name)

    @property
    def gradient_checkpointing(self) -> bool:
        """Whether activation (gradient) checkpointing is currently enabled.

        Default ``False``. Models that support checkpointing override this together with
        :meth:`set_gradient_checkpointing`, so callers can switch it off for a scoped
        operation and restore the previous setting afterwards.
        """
        return False

    def set_gradient_checkpointing(self, enabled: bool) -> None:  # noqa: B027 — default no-op; see docstring
        """Turn activation checkpointing on or off in place.

        The default implementation is a no-op for models without checkpointing. Overrides
        must keep :attr:`gradient_checkpointing` in step.
        """

    def gradient_checkpointing_state(self) -> object:
        """Snapshot of the checkpointing configuration, for :meth:`restore_gradient_checkpointing`.

        The default is the :attr:`gradient_checkpointing` flag. A model whose components are
        switched separately overrides this pair so a scoped change, such as
        :func:`regrex.interpretation.tangermeme.wrappers.gradient_checkpointing_disabled`, puts
        every component back as it was rather than switching them all on.
        """
        return self.gradient_checkpointing

    def restore_gradient_checkpointing(self, state: object) -> None:
        """Put checkpointing back as :meth:`gradient_checkpointing_state` recorded it."""
        self.set_gradient_checkpointing(bool(state))

    def disable_gradient_checkpointing(self) -> None:
        """Disable gradient checkpointing for interpretability tools (e.g., DeepLIFT/SHAP).

        Gradient checkpointing is incompatible with attribution methods that require
        multiple backward passes through the same activations. Prefer
        `regrex.interpretation.tangermeme.wrappers.gradient_checkpointing_disabled()`,
        which restores the previous setting afterwards.
        """
        self.set_gradient_checkpointing(False)

    def predict_on_design(
        self,
        x: torch.Tensor,
        padding_mode: str = "random",
        reduce: str | None = "mean",
        target_tracks: list[int] | None = None,
        species: str | None = None,
        fill: "FillConfig | None" = None,
        return_content_mask: bool = False,
        fill_template: torch.Tensor | None = None,
        source_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Run inference on a short design sequence with a configurable fill strategy.

        Takes a one-hot encoded sequence shorter than the model's `input_length`,
        fills the flanks out to the required length using a selectable, reproducible
        strategy (see `regrex.utils.fill_strategies`), runs the forward pass via
        `forward_onehot()` (preserving gradient flow through the insert), extracts
        the output bins for the design region, and optionally reduces across bins and
        selects specific tracks.

        This is the primary interface for generation (Ledidi oracle) and for inference
        on regions shorter than the model's full input window.

        Parameters
        ----------
        x
            One-hot encoded sequence, channels-first: `(B, 4, design_length)`.
            This is the format Ledidi works with during optimization.
        padding_mode
            Shorthand fill-strategy name (`'random'`, `'N'`, `'genomic'`, ...).
            Ignored when `fill` is provided; passing both a non-default
            `padding_mode` and `fill` raises.
        reduce
            How to reduce across output bins: `'mean'`, `'sum'`, `'max'`, or
            `None` to keep all bins.
        target_tracks
            Indices of tracks to return.  `None` returns all tracks.
        species
            For multi-species models, which species head to use.  Ignored by
            single-species models.
        fill
            `FillConfig` selecting the fill
            strategy, insert placement, seed, per-strategy kwargs, and
            `include_fill_in_signal`.  `None` builds `FillConfig(strategy=padding_mode)`
            for backward compatibility.
        return_content_mask
            If `True`, also return the bp-resolution `content_mask` `(B, input_length)`
            (`True` = insert, `False` = fill).
        source_mask
            Optional authoritative boolean `(1|B, design_length)` mask. Placement
            preserves it independently of base encoding, including masked ordinary bases.
        fill_template
            Optional fixed context `(1|B, input_length, 4)` materialized by a
            generation oracle. The current insert replaces its insert positions.

        Returns
        -------
        The prediction tensor (`(B, n_tracks)` if `reduce` is set, else
        `(B, design_bins, n_tracks)`), or `(prediction, content_mask)` when
        `return_content_mask=True`.

        Notes
        -----
        `include_fill_in_signal` (on `fill`) controls whether the extracted output
        includes fill positions:

        - binned models (`output_bins > 1`): `None`/`False` extract the insert
          bins only (the default); `True` returns all output bins.
        - scalar/GAP models (`output_bins == 1`): models that consume content masks
          exclude fill for `None`/`False` and include it for `True`. Models without
          masked pooling include fill for `None`/`True` and reject explicit `False`.

        Non-`center` placement is only defined when the output spans the full input
        (`output_bins * bin_size == input_length`) for binned models; otherwise it raises.
        """
        from regrex.utils.fill_strategies import (
            FillConfig,
            compute_placement_geometry,
            fill_design_to_length,
        )

        # Resolve fill configuration (backward compatible with padding_mode).
        if fill is None:
            fill = FillConfig(strategy=padding_mode)
        elif padding_mode != "random":
            msg = (
                f"Pass either `padding_mode` or `fill`, not both: got padding_mode={padding_mode!r} "
                f"together with an explicit fill config. Set the strategy on `fill` instead."
            )
            logger.error(msg)
            raise ValueError(msg)

        # Architectural minimum-context floor — fail loudly with expected vs actual.
        if self.input_length < self.min_input_length:
            msg = (
                f"{self.__class__.__name__} window input_length={self.input_length} bp is below the "
                f"architectural minimum context min_input_length={self.min_input_length} bp. "
                f"Configure a larger input_length."
            )
            logger.error(msg)
            raise ValueError(msg)

        design = x.permute(0, 2, 1)  # (B, 4, design_length) -> (B, design_length, 4)
        design_length = design.shape[1]
        geometry = compute_placement_geometry(design_length, self.input_length, self.bin_size, fill.placement)

        x_padded, content_mask = fill_design_to_length(
            design, self.input_length, self.bin_size, fill, fill_template=fill_template, source_mask=source_mask
        )
        x_padded.requires_grad_(True)

        include_fill = fill.include_fill_in_signal

        # Forward pass via the differentiable one-hot path. Content-mask consumers
        # exclude fill by default; callers can explicitly request the full frame.
        if self.consumes_content_mask and include_fill is not True:
            out = self.forward_onehot(  # type: ignore[call-arg]
                x_padded,
                species=species,
                content_mask=content_mask,
            )
        else:
            out = self.forward_onehot(x_padded, species=species)

        # Validate that the actual output matches the declared output_bins.
        actual_output_bins = out.shape[1]
        if actual_output_bins != self.output_bins:
            msg = (
                f"Model returned {actual_output_bins} output bins but output_bins property "
                f"reports {self.output_bins}. This mismatch will produce incorrect bin "
                f"extraction. Fix the model's output_bins configuration."
            )
            logger.error(msg)
            raise ValueError(msg)

        if self.output_bins == 1:
            # Scalar/GAP: excluding fill requires a content-mask-aware pooling path.
            if include_fill is False and not self.consumes_content_mask:
                msg = (
                    "include_fill_in_signal=False is not achievable for a scalar/GAP model "
                    f"(output_bins=1): its single bin pools the entire {self.input_length} bp window "
                    "including fill. Use include_fill_in_signal=True/None, a content-mask-aware "
                    "pooling model, or a binned model."
                )
                logger.error(msg)
                raise ValueError(msg)
            bin_start, bin_end = 0, 1
        elif include_fill is True:
            bin_start, bin_end = 0, self.output_bins
        else:
            design_bins = geometry.design_bins
            bin_start, bin_end = geometry.output_bin_slice(self.output_bins, fill.placement)

            if bin_start < 0 or bin_end > self.output_bins:
                msg = (
                    f"Design region ({design_bins} bins, {geometry.adjusted_design_length} bp) exceeds "
                    f"model output ({self.output_bins} bins, {self.output_bins * self.bin_size} bp). "
                    f"bin_start={bin_start}, bin_end={bin_end}. "
                    f"The design sequence is too long for this model's output window."
                )
                logger.error(msg)
                raise ValueError(msg)

        # Select target tracks
        if target_tracks is not None:
            y = out[:, bin_start:bin_end, target_tracks]
        else:
            y = out[:, bin_start:bin_end, :]

        # Reduce across bins
        if reduce is None:
            pass
        elif reduce == "mean":
            y = y.mean(dim=1)
        elif reduce == "sum":
            y = y.sum(dim=1)
        elif reduce == "max":
            y = y.max(dim=1).values
        else:
            raise ValueError(f"Unknown reduce mode: {reduce}")

        if return_content_mask:
            return y, content_mask
        return y
