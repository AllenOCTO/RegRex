"""Shared head resolution and attachment for finetuning.

One builder serves the CLI (``BaseLightningModule._build_finetuning_model``) and the
Python API. A head config names the head class in ``_target_`` and, optionally, the
backbone cut point it attaches at (``attach``; default ``"output"``, the whole model)::

    _target_: regrex.models.readout_head.ScalarReadoutHead
    attach: encoder
    pooling:
      _target_: regrex.models.pooling.FlattenPool
      n_bins: auto
    hidden_sizes: [1024]

The builder fills ``in_channels`` (from the cut point), ``num_tracks`` (from the data
targets) and the input length (from the data); head configs never set them. A pooling
parameter listed in the pooling class's ``auto_params`` may be written ``auto`` and
resolves to the cut point's bin count, ``ceil(input_length / cut.bin_size)``. The
resolved config (for example ``n_bins: 3`` for 281 bp) is what a checkpoint saves, so a
reload needs no data.

Geometry rules are evaluated per composition: a head at ``output`` keeps the backbone's
geometry and its ``constraints``; a head at a cut point takes the data length under the
cut point's and the head's own constraints instead.
"""

from collections.abc import Mapping, Sequence
from typing import Any, cast

import hydra
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from regrex.models.base import BaseModel, CutPoint, KernelGroup, ModelConstraints, raise_constraint_violations
from regrex.models.head_adapters import (
    BaseAdapter,
    DilatedCNNAdapter,
    dilated_cnn_output_rows,
    dilated_cnn_with_linear_output,
)
from regrex.models.pooling import AdaptiveAvgPoolFlatten
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import indices_to_onehot

logger = setup_logger(__name__)

OUTPUT_CUT_POINT = "output"
AUTO = "auto"
# Keys that describe the head format rather than head-class parameters.
_FORMAT_KEYS = ("_target_", "attach")
# Parameters the builder fills; a head config must not set them.
_BUILDER_KEYS = ("in_channels", "num_tracks", "input_length")


def _plain_copy(head_config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a resolved, plain-container deep copy of ``head_config``."""
    if OmegaConf.is_config(head_config):
        return cast(dict[str, Any], OmegaConf.to_container(head_config, resolve=True))
    return cast(dict[str, Any], OmegaConf.to_container(OmegaConf.create(dict(head_config)), resolve=True))


def _head_class(config: Mapping[str, Any]) -> type:
    """Return the head class named by ``config['_target_']``, which must declare its backbones."""
    target = config.get("_target_")
    if not isinstance(target, str):
        msg = (
            "Head config has no '_target_' naming the head class; use a head from conf/head/ "
            "(e.g. _target_: regrex.models.head_adapters.EnformerAdapter). A checkpoint saved with an "
            "earlier head block cannot be loaded; retrain it with a current head block."
        )
        logger.error(msg)
        raise ValueError(msg)
    head_cls = hydra.utils.get_class(target)
    if not callable(getattr(head_cls, "accepted_backbones", None)):
        msg = f"Head class {head_cls.__name__} does not declare accepted_backbones(); it cannot be used as a head."
        logger.error(msg)
        raise ValueError(msg)
    return head_cls


def _declared_cut_points(backbone_cls: type[BaseModel]) -> tuple[str, ...]:
    return (OUTPUT_CUT_POINT, *backbone_cls.cut_points)


def _check_backbone(head_cls: type, backbone_cls: type[BaseModel], attach: str) -> CutPoint | None:
    """Check the head accepts the backbone at ``attach``; return the cut point (``None`` at output)."""
    accepted = head_cls.accepted_backbones()  # type: ignore[attr-defined]
    if attach == OUTPUT_CUT_POINT:
        if accepted is None:
            msg = (
                f"Head {head_cls.__name__} attaches at a backbone cut point; set 'attach' to one of "
                f"{tuple(backbone_cls.cut_points)} ({backbone_cls.__name__} declares {_declared_cut_points(backbone_cls)})."
            )
            logger.error(msg)
            raise ValueError(msg)
        cut = None
    else:
        if attach not in backbone_cls.cut_points:
            msg = (
                f"Head {head_cls.__name__} needs a backbone with an {attach!r} cut point; "
                f"{backbone_cls.__name__} declares {_declared_cut_points(backbone_cls)}."
            )
            logger.error(msg)
            raise ValueError(msg)
        cut = backbone_cls.cut_points[attach]
    if accepted is not None and not issubclass(backbone_cls, accepted):
        msg = (
            f"Head {head_cls.__name__} accepts {tuple(cls.__name__ for cls in accepted)} backbones; "
            f"got {backbone_cls.__name__}. Choose the head config for this backbone (conf/head/)."
        )
        logger.error(msg)
        raise ValueError(msg)
    return cut


def _fill_auto(node: Any, input_bins: int | None, missing: str, head_name: str, auto_keys: tuple[str, ...] = ()) -> Any:
    """Replace ``auto`` values of the owning class's ``auto_params`` with ``input_bins``.

    ``missing`` is the error for an ``auto`` that cannot resolve (``{key}`` is filled in).
    """
    if isinstance(node, Mapping):
        if "_target_" in node:
            auto_keys = tuple(getattr(hydra.utils.get_object(node["_target_"]), "auto_params", ()))
        filled = {}
        for key, value in node.items():
            if value == AUTO:
                if key not in auto_keys:
                    msg = f"Head {head_name}: {key!r} cannot be 'auto'; set a value."
                    logger.error(msg)
                    raise ValueError(msg)
                if input_bins is None:
                    msg = missing.format(key=key)
                    logger.error(msg)
                    raise ValueError(msg)
                filled[key] = input_bins
            else:
                filled[key] = _fill_auto(value, input_bins, missing, head_name)
        return filled
    if isinstance(node, list):
        return [_fill_auto(item, input_bins, missing, head_name) for item in node]
    return node


def _head_params(config: Mapping[str, Any]) -> dict[str, Any]:
    """Head-class parameters from the config: format keys dropped, nothing instantiated."""
    return {key: value for key, value in config.items() if key not in _FORMAT_KEYS}


def _instantiate_params(config: Mapping[str, Any]) -> dict[str, Any]:
    """Head-class keyword arguments: format keys dropped, nested ``_target_`` configs instantiated."""
    return {
        key: hydra.utils.instantiate(value) if isinstance(value, Mapping) and "_target_" in value else value
        for key, value in _head_params(config).items()
    }


def _check_cut_path(
    head_cls: type,
    params: Mapping[str, Any],
    backbone_cls: type[BaseModel],
    attach: str,
    cut: CutPoint,
    input_length: int,
) -> None:
    """Raise one ``ValueError`` listing every cut-point and head rule ``input_length`` violates."""
    head_constraints: ModelConstraints | None = head_cls.constraints_for(params, cut)  # type: ignore[attr-defined]
    if head_constraints is None or head_constraints.output_geometry != "scalar":
        msg = f"Head {head_cls.__name__} at cut point {attach!r}: only scalar-output heads attach at cut points."
        logger.error(msg)
        raise NotImplementedError(msg)
    problems = []
    if cut.constraints is not None:
        problems += cut.constraints.violations(input_length=input_length, bin_size=cut.bin_size, output_bins=None)
    problems += head_constraints.violations(input_length=input_length, bin_size=1, output_bins=1)
    raise_constraint_violations(f"head {head_cls.__name__} at {backbone_cls.__name__} cut point {attach!r}", problems)


def resolve_head_config(
    head_config: Mapping[str, Any],
    backbone_cls: type[BaseModel],
    *,
    input_length: int | None,
) -> dict[str, Any]:
    """Check a head config against a backbone class and resolve its ``auto`` parameters.

    Args:
        head_config: Head block (``_target_``, optional ``attach``, head parameters).
        backbone_cls: Class of the backbone the head attaches to.
        input_length: Effective input length in bp (from the data), or ``None`` when
            unknown; then ``auto`` parameters raise and length rules are not checked.

    Returns:
        A plain-container copy with every ``auto`` replaced by its integer value.
        Nothing is instantiated: head constraints read the config parameters.

    Raises:
        ValueError: The head class is missing or does not accept the backbone, the cut
            point is not declared, a builder-owned key is set, ``auto`` cannot be
            resolved, or the composition violates a geometry rule (one combined message).
    """
    config = _plain_copy(head_config)
    head_cls = _head_class(config)
    for key in _BUILDER_KEYS:
        if key in config:
            msg = (
                f"Head config sets {key!r}, which the head builder fills (in_channels from the cut point, "
                f"num_tracks from the data targets, input_length from the data); remove it."
            )
            logger.error(msg)
            raise ValueError(msg)
    attach = config.get("attach", OUTPUT_CUT_POINT)
    cut = _check_backbone(head_cls, backbone_cls, attach)
    if cut is None:
        missing = f"Head {head_cls.__name__}: {{key}}: auto resolves from a cut point's bin count; set a value."
        input_bins = None
    else:
        missing = (
            f"Head {head_cls.__name__} needs the input length to resolve {{key}}: auto; "
            "pass input_length or a resolved {key}."
        )
        input_bins = None if input_length is None else cut.input_bins(input_length)
    resolved = cast(dict[str, Any], _fill_auto(config, input_bins, missing, head_cls.__name__))
    if cut is None:
        return resolved
    if input_length is not None:
        _check_cut_path(head_cls, _head_params(resolved), backbone_cls, attach, cut, input_length)
    return resolved


def check_model_geometry(model: BaseModel) -> None:
    """Check a built model's own geometry against its class ``constraints`` (if declared)."""
    constraints = type(model).constraints
    if constraints is None:
        return
    constraints.check(
        input_length=model.input_length,
        bin_size=model.bin_size,
        output_bins=model.output_bins,
        subject=type(model).__name__,
    )


def replaces_saved_head(backbone: BaseModel, head_config: Mapping[str, Any]) -> bool:
    """Whether *head_config* may replace the head *backbone* already carries.

    Only a :class:`~regrex.models.head_adapters.DilatedCNNAdapter` replaced by another
    ``DilatedCNNAdapter`` at ``output`` is supported: the saved readout is discarded and
    the backbone is kept. Other saved heads (and any head at a cut point) are not.
    """
    config = _plain_copy(head_config)
    return (
        isinstance(backbone, DilatedCNNAdapter)
        and config.get("attach", OUTPUT_CUT_POINT) == OUTPUT_CUT_POINT
        and issubclass(_head_class(config), DilatedCNNAdapter)
    )


def attach_head(
    backbone: BaseModel,
    head_config: Mapping[str, Any],
    *,
    num_tracks: int,
    input_length: int | None,
) -> tuple[BaseAdapter, dict[str, Any]]:
    """Build the finetuning model for ``backbone`` and ``head_config``.

    Args:
        backbone: Loaded backbone; a head at ``output`` replaces its prediction head in place.
            A saved ``DilatedCNNAdapter`` is unwrapped first when the new head is also one
            (see :func:`replaces_saved_head`).
        head_config: Head block; see the module docstring.
        num_tracks: Output track count ``C`` of the new head.
        input_length: Effective input length in bp from the data. Required for a head at
            a cut point; ``None`` otherwise skips nothing (output heads keep the
            backbone's geometry).

    Returns:
        ``(model, resolved_head_config)``; save the resolved config for reconstruction.
    """
    if replaces_saved_head(backbone, head_config):
        # Reuse the backbone; the saved readout is replaced below, so adapters never nest.
        backbone = dilated_cnn_with_linear_output(backbone, action="replace the head of")
    resolved = resolve_head_config(head_config, type(backbone), input_length=input_length)
    head_cls = _head_class(resolved)
    attach = resolved.get("attach", OUTPUT_CUT_POINT)
    params = _instantiate_params(resolved)
    if attach == OUTPUT_CUT_POINT:
        check_model_geometry(backbone)
        model = head_cls(backbone, num_tracks, **params)
        logger.info(f"Attached {head_cls.__name__} at {type(backbone).__name__} output with {num_tracks} tracks")
        return cast(BaseAdapter, model), resolved
    if input_length is None:
        msg = (
            f"Head {head_cls.__name__} at cut point {attach!r} takes the input length from the data; pass input_length."
        )
        logger.error(msg)
        raise ValueError(msg)
    cut = type(backbone).cut_points[attach]
    readout = head_cls(in_channels=cut.channels, num_tracks=num_tracks, **params)
    model = AttachedHeadModel(backbone, readout, attach=attach, input_length=input_length, num_tracks=num_tracks)
    logger.info(
        f"Attached {head_cls.__name__} at {type(backbone).__name__} cut point {attach!r} "
        f"({cut.input_bins(input_length)} bins x {cut.channels} channels for {input_length} bp) "
        f"with {num_tracks} tracks"
    )
    return model, resolved


def select_outputs(model: BaseModel, names: Sequence[str]) -> tuple[BaseAdapter, dict[str, Any]]:
    """Keep only the learned outputs called *names*, in that order, rebuilt by :func:`attach_head`.

    Supports a DilatedCNN, or a saved DilatedCNNAdapter over one, with a plain linear
    readout, saved distinct track names and an element-wise output activation
    (:func:`~regrex.models.head_adapters.dilated_cnn_output_rows` checks all of it before
    anything changes). The head config that rebuilds this readout over the same
    checkpoint (``DilatedCNNAdapter`` with the saved ``dense_bias``) is attached like any
    head, then every new readout parameter is overwritten with the saved rows of *names*.
    So the result keeps the learned weights, biases (or their absence) and activation, the
    global RNG is untouched, and that config plus the saved weights reload it exactly.

    *model*'s backbone is reused and its ``output_linear`` replaced, as with any head.

    Returns:
        ``(model, resolved_head_config)``, as :func:`attach_head`; save the config for
        reconstruction together with ``target_names == list(names)``.

    Raises:
        ValueError: See :func:`~regrex.models.head_adapters.dilated_cnn_output_rows`.
    """
    rows = dilated_cnn_output_rows(model, names)
    saved = dilated_cnn_with_linear_output(model, action="select outputs of").output_linear
    weight = saved.weight.detach()[rows].clone()
    bias = None if saved.bias is None else saved.bias.detach()[rows].clone()
    head_config: dict[str, Any] = {
        "_target_": f"{DilatedCNNAdapter.__module__}.{DilatedCNNAdapter.__qualname__}",
        "dense_bias": bias is not None,
    }
    with torch.random.fork_rng(devices=[]):  # its initial values are all overwritten below
        adapter, resolved = attach_head(model, head_config, num_tracks=len(names), input_length=None)
    readout = cast(nn.Linear, adapter.base_model.output_linear).to(device=weight.device, dtype=weight.dtype)
    if readout.weight.shape != weight.shape or (readout.bias is None) != (bias is None):
        msg = (
            f"Selected readout {readout} does not match the saved rows {tuple(weight.shape)} (bias={bias is not None})."
        )
        logger.error(msg)
        raise RuntimeError(msg)
    with torch.no_grad():
        readout.weight.copy_(weight)
        if bias is not None:
            readout.bias.copy_(bias)
    readout.weight.requires_grad_(saved.weight.requires_grad)
    if bias is not None:
        readout.bias.requires_grad_(cast(torch.Tensor, saved.bias).requires_grad)
    adapter.target_names = list(names)
    return adapter, resolved


class AttachedHeadModel(BaseAdapter):
    """A scalar head attached at a backbone cut point: ``readout(base_model.embed(x, at))``.

    Submodules are ``base_model`` (the backbone, including layers after the cut point
    that this model does not run) and ``readout`` (the head). Freezing groups are the
    cut point's groups prefixed with ``base_model.`` plus ``head`` (``readout``).

    Output is ``(B, 1, C)``; ``input_length`` is the data length the head was built for.
    With :class:`~regrex.models.pooling.AdaptiveAvgPoolFlatten` pooling it consumes a
    ``content_mask``: each sample's centered biological span is extracted before
    encoding, and equal-length spans are encoded together, so the cut-point context does
    not depend on the surrounding fill.
    """

    def __init__(
        self,
        model: BaseModel,
        readout: nn.Module,
        *,
        attach: str,
        input_length: int,
        num_tracks: int,
    ) -> None:
        """
        Args:
            model: Backbone declaring the cut point ``attach``.
            readout: Head mapping ``(B, input_bins, channels)`` to ``(B, 1, C)``.
            attach: Cut point name.
            input_length: Input length in bp the head was built for.
            num_tracks: Output track count ``C``.
        """
        super().__init__(model, num_tracks)
        self.readout = readout
        self._attach = attach
        self._cut = type(model).cut_points[attach]
        self._input_length = input_length

    @property
    def regularization_groups(self) -> Mapping[str, tuple[KernelGroup, ...]]:
        """Select only the declared cut-point backbone kernels and the executed readout."""
        if self._cut.regularization_groups is None:
            return {}
        groups = {
            name: tuple(group.prefixed("base_model") for group in selections)
            for name, selections in self._cut.regularization_groups.items()
        }
        groups["kernels"] = (*groups.get("kernels", ()), KernelGroup(("readout",)))
        return groups

    def forward(self, x: torch.Tensor, content_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Integer-encoded ``(B, L)`` input -> ``(B, 1, C)``."""
        return self.forward_onehot(indices_to_onehot(x), content_mask=content_mask)

    def forward_onehot(
        self,
        x: torch.Tensor,
        species: str | None = None,
        content_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass with one-hot input; gradients are preserved.

        Args:
            x: One-hot ``(B, L, 4)`` sequence.
            species: Unused.
            content_mask: Optional bp-resolution ``(B, L)`` boolean mask. With adaptive
                pooling, ``True`` positions must form one centered, contiguous span per sample.

        Returns:
            ``(B, 1, C)`` predictions.
        """
        if content_mask is not None and self.consumes_content_mask:
            return self._forward_content_spans(x, content_mask)
        return self.readout(self.base_model.embed(x, at=self._attach))

    def _forward_content_spans(self, x: torch.Tensor, content_mask: torch.Tensor) -> torch.Tensor:
        """Encode equal-length biological spans together, preserving order and gradients."""
        input_shape = (x.size(0), x.size(1))
        if tuple(content_mask.shape) != input_shape:
            msg = f"content_mask shape {tuple(content_mask.shape)} must match sequence shape {input_shape}."
            logger.error(msg)
            raise ValueError(msg)
        if content_mask.dtype != torch.bool:
            msg = f"content_mask must have dtype bool, got {content_mask.dtype}."
            logger.error(msg)
            raise ValueError(msg)

        content_mask = content_mask.to(device=x.device)
        valid_bp = content_mask.sum(dim=1)
        if not bool((valid_bp > 0).all()):
            msg = "content_mask must contain a non-empty valid span for every sample."
            logger.error(msg)
            raise ValueError(msg)
        # A centred content span is the centre-pad inverse of a centre crop (see
        # regrex.utils.crop_geometry): start = (L - valid) // 2, computed per sample.
        bp_start = (input_shape[1] - valid_bp) // 2
        bp_positions = torch.arange(input_shape[1], device=content_mask.device).unsqueeze(0)
        expected_mask = (bp_positions >= bp_start.unsqueeze(1)) & (bp_positions < (bp_start + valid_bp).unsqueeze(1))
        if not bool((content_mask == expected_mask).all()):
            msg = "content_mask must contain one centered contiguous valid span per sample."
            logger.error(msg)
            raise ValueError(msg)

        predictions = []
        sample_order = []
        for length in valid_bp.unique():
            sample_indices = torch.where(valid_bp == length)[0]
            sequences = x[sample_indices][content_mask[sample_indices]].reshape(sample_indices.numel(), -1, x.size(2))
            embedding = self.base_model.embed(sequences, at=self._attach)  # (B_span, input_bins, channels)
            expected_bins = self._cut.input_bins(sequences.size(1))
            if embedding.size(1) != expected_bins:
                msg = (
                    f"{type(self.base_model).__name__} cut point {self._attach!r} returned {embedding.size(1)} bins "
                    f"for L={sequences.size(1)}; expected ceil(L / {self._cut.bin_size}) = {expected_bins}."
                )
                logger.error(msg)
                raise ValueError(msg)
            predictions.append(self.readout(embedding))
            sample_order.append(sample_indices)
        return torch.cat(predictions, dim=0)[torch.cat(sample_order).argsort()]

    @property
    def consumes_content_mask(self) -> bool:
        """Consume bp masks only for valid-span adaptive pooling."""
        return isinstance(getattr(self.readout, "pooling", None), AdaptiveAvgPoolFlatten)

    @property
    def cut_point(self) -> CutPoint:
        """The backbone cut point the head reads; its constraints bound the input length, not the backbone's."""
        return self._cut

    @property
    def input_length(self) -> int:
        """Input length in bp the head was built for (the data length)."""
        return self._input_length

    @property
    def bin_size(self) -> int:
        """1: one value per sequence."""
        return 1

    @property
    def output_bins(self) -> int:
        """1: one value per sequence."""
        return 1

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """Cut-point groups under ``base_model.`` plus ``head`` (the readout)."""
        groups = {group: [f"base_model.{path}" for path in paths] for group, paths in self._cut.freezing.items()}
        groups["head"] = ["readout"]
        return groups
