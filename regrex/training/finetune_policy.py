"""Fine-tuning policy: parameter freezing *and* module train/eval mode in one place.

A fine-tuning policy answers two independent questions for every module of a model:

* **Trainability** — does the module's parameters receive gradients (``requires_grad``)?
* **Module mode** — does the module run in ``train()`` (BatchNorm updates its running
  statistics, Dropout drops) or ``eval()`` (statistics frozen, Dropout is identity)?

Freezing ``requires_grad`` alone is not enough: Lightning calls ``model.train()`` on the
whole module at every training epoch, so a "frozen" backbone would keep adapting its
BatchNorm running statistics and applying Dropout noise. The resolved policy is therefore
re-asserted at each Lightning train-mode transition
(:class:`~regrex.models.lightning_module.BaseLightningModule`).

Supported modes:

``head_only``
    Backbone frozen and kept in ``eval()``; only the head group(s) are trainable and in
    ``train()``. Fails loudly when no trainable head group can be identified.
``full``
    Everything trainable and in ``train()``.
``custom``
    Explicit ``trainable_groups`` (everything else frozen), ``frozen_groups`` (everything
    else trainable), or both when selected trainable groups must override a broader frozen
    group. Module modes are derived from trainability, never specified separately.

BatchNorm adaptation (letting frozen normalization layers keep updating their running
statistics on the fine-tuning data) is opt-in via ``adapt_batchnorm`` and off by default.

Example config::

    finetuning:
      policy:
        mode: head_only
        adapt_batchnorm: false
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm

from regrex.training.freezing import freeze_params, resolve_group_modules, unfreeze_params
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

PolicyMode = Literal["head_only", "full", "custom"]

#: Default ``freezing_structure`` group treated as "the head" by ``head_only``.
DEFAULT_HEAD_GROUPS: tuple[str, ...] = ("head",)

_VALID_MODES: tuple[str, ...] = ("head_only", "full", "custom")

_LEGACY_KEYS: tuple[str, ...] = ("freeze_groups", "unfreeze_groups", "freezing_structure")


@dataclass(frozen=True)
class FinetunePolicy:
    """Serializable description of which modules train and in which module mode.

    Attributes:
        mode: ``"head_only"``, ``"full"`` or ``"custom"``.
        trainable_groups: ``freezing_structure`` groups kept trainable (and in
            ``train()``); everything else is frozen and kept in ``eval()`` unless
            ``frozen_groups`` is also set, in which case these groups are applied last
            as explicit trainable overrides.
        frozen_groups: ``custom``-only alternative: groups frozen and kept in ``eval()``
            while everything else stays trainable.
        adapt_batchnorm: When ``True``, frozen BatchNorm layers stay in ``train()`` so
            their running statistics adapt to the fine-tuning data.
        freezing_structure: Optional override of the model's ``freezing_structure``.
    """

    mode: PolicyMode = "head_only"
    trainable_groups: tuple[str, ...] = ()
    frozen_groups: tuple[str, ...] = ()
    adapt_batchnorm: bool = False
    freezing_structure: dict[str, list[str]] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            msg = f"Unknown fine-tuning policy mode '{self.mode}'. Valid modes: {list(_VALID_MODES)}."
            logger.error(msg)
            raise ValueError(msg)
        if self.mode == "full" and (self.trainable_groups or self.frozen_groups):
            msg = "Policy mode 'full' trains the whole model; remove trainable_groups/frozen_groups."
            logger.error(msg)
            raise ValueError(msg)
        if self.mode == "head_only" and self.frozen_groups:
            msg = "Policy mode 'head_only' derives frozen modules automatically; use mode 'custom' for frozen_groups."
            logger.error(msg)
            raise ValueError(msg)
        if self.mode == "custom":
            if not self.trainable_groups and not self.frozen_groups:
                msg = "Policy mode 'custom' requires trainable_groups or frozen_groups (empty is ambiguous)."
                logger.error(msg)
                raise ValueError(msg)

    @property
    def effective_trainable_groups(self) -> tuple[str, ...]:
        """Groups kept trainable, with the ``head_only`` default applied."""
        if self.mode == "head_only":
            return self.trainable_groups or DEFAULT_HEAD_GROUPS
        return self.trainable_groups

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> "FinetunePolicy":
        """Build a policy from a ``finetuning.policy`` config mapping.

        Args:
            config: Mapping with ``mode`` and optional ``trainable_groups``,
                ``frozen_groups``, ``adapt_batchnorm`` and ``freezing_structure``.
                ``None`` or empty yields the ``head_only`` default.

        Returns:
            The parsed policy.

        Raises:
            ValueError: If the mapping contains unknown or legacy keys, or an
                inconsistent group specification.
        """
        if not config:
            return cls(mode="head_only")

        plain = dict(config)
        legacy = [key for key in _LEGACY_KEYS[:2] if key in plain]
        if legacy:
            msg = (
                f"finetuning.policy does not accept legacy freezing keys {legacy}. "
                "Use mode: custom with trainable_groups / frozen_groups instead."
            )
            logger.error(msg)
            raise ValueError(msg)

        known = {"mode", "trainable_groups", "frozen_groups", "adapt_batchnorm", "freezing_structure"}
        unknown = sorted(set(plain) - known)
        if unknown:
            msg = f"Unknown finetuning.policy keys {unknown}. Valid keys: {sorted(known)}."
            logger.error(msg)
            raise ValueError(msg)

        return cls(
            mode=cast(PolicyMode, plain.get("mode", "head_only")),
            trainable_groups=_as_group_tuple(plain.get("trainable_groups")),
            frozen_groups=_as_group_tuple(plain.get("frozen_groups")),
            adapt_batchnorm=bool(plain.get("adapt_batchnorm", False)),
            freezing_structure=plain.get("freezing_structure"),
        )

    @classmethod
    def from_legacy_freezing_config(cls, freezing_config: Mapping[str, Any]) -> "FinetunePolicy":
        """Translate a deprecated inline ``finetuning.freezing`` block into a policy.

        ``unfreeze_groups`` maps to ``custom`` with those groups trainable;
        ``freeze_groups`` maps to ``custom`` with those groups frozen. An empty
        ``freeze_groups`` (nothing frozen) maps to ``full``.

        Args:
            freezing_config: The legacy mapping.

        Returns:
            The equivalent policy. Module modes are derived from trainability, so
            ``requires_grad`` semantics are preserved exactly while frozen modules
            additionally stop updating BatchNorm statistics.
        """
        plain = dict(freezing_config)
        unfreeze_groups = _as_group_tuple(plain.get("unfreeze_groups"))
        freeze_groups = _as_group_tuple(plain.get("freeze_groups"))
        structure = plain.get("freezing_structure")

        if unfreeze_groups and freeze_groups:
            msg = "Cannot specify both freeze_groups and unfreeze_groups. Use one or the other."
            logger.error(msg)
            raise ValueError(msg)

        logger.warning(
            "finetuning.freezing is deprecated and will be removed; it toggles requires_grad only. "
            "Use the finetune_policy config group (finetuning.policy) instead — it also controls "
            "module train/eval mode so frozen modules stop updating BatchNorm statistics."
        )

        if unfreeze_groups:
            return cls(mode="custom", trainable_groups=unfreeze_groups, freezing_structure=structure)
        if freeze_groups:
            return cls(mode="custom", frozen_groups=freeze_groups, freezing_structure=structure)
        return cls(mode="full", freezing_structure=structure)

    def with_additional_trainable_groups(self, groups: Sequence[str]) -> "FinetunePolicy":
        """Return a policy that also trains the requested groups in the next stage.

        Args:
            groups: Named freezing groups to unfreeze, preserving existing overrides.

        Returns:
            The expanded policy, or this policy when no expansion is needed.
        """
        extra = _as_group_tuple(groups)
        if self.mode == "full" or not extra:
            return self
        merged = tuple(dict.fromkeys(self.effective_trainable_groups + extra))
        return FinetunePolicy(
            mode="custom",
            trainable_groups=merged,
            frozen_groups=self.frozen_groups,
            adapt_batchnorm=self.adapt_batchnorm,
            freezing_structure=self.freezing_structure,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, checkpoint-serializable representation."""
        config: dict[str, Any] = {
            "mode": self.mode,
            "trainable_groups": list(self.trainable_groups),
            "frozen_groups": list(self.frozen_groups),
            "adapt_batchnorm": self.adapt_batchnorm,
        }
        if self.freezing_structure is not None:
            config["freezing_structure"] = {str(group): list(paths) for group, paths in self.freezing_structure.items()}
        return config

    def resolve(self, model: nn.Module) -> "ResolvedFinetunePolicy":
        """Resolve group names against a model into an ordered apply plan.

        Args:
            model: The fine-tuning model (adapter or pretrained model).

        Returns:
            The resolved policy, ready to apply.

        Raises:
            ValueError: If ``head_only`` cannot identify a trainable head, or a named
                group is absent from the model's ``freezing_structure``.
        """
        return _resolve_policy(self, model)


def _as_group_tuple(value: object) -> tuple[str, ...]:
    """Normalize a group specification (``None`` / str / sequence) to a tuple of names."""
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(str(v) for v in value)
    msg = f"Expected a group name or sequence of group names, got {type(value).__name__}."
    logger.error(msg)
    raise ValueError(msg)


@dataclass(frozen=True)
class ResolvedFinetunePolicy:
    """A :class:`FinetunePolicy` bound to a concrete model.

    ``steps`` is an *ordered* list of ``(modules, trainable)`` stages applied in sequence;
    ordering makes nesting unambiguous (e.g. a head living inside a frozen backbone is
    first frozen with the backbone, then unfrozen as the last step).
    """

    policy: FinetunePolicy
    model: nn.Module
    steps: tuple[tuple[tuple[nn.Module, ...], bool], ...]
    frozen_group_names: tuple[str, ...]
    trainable_group_names: tuple[str, ...]

    def apply(self) -> None:
        """Apply parameter trainability and module modes."""
        self.apply_parameter_state()
        self.apply_module_modes()

    def apply_parameter_state(self) -> None:
        """Set ``requires_grad`` on every parameter according to the policy."""
        for modules, trainable in self.steps:
            for module in modules:
                if trainable:
                    unfreeze_params(module)
                else:
                    freeze_params(module)

    def apply_module_modes(self) -> None:
        """Set ``train()`` / ``eval()`` on every module according to the policy.

        Must be re-applied after any call that flips the whole model's mode (Lightning
        does this at every training epoch and around validation).
        """
        for modules, trainable in self.steps:
            for module in modules:
                module.train(trainable)
        if self.policy.adapt_batchnorm:
            for module in self.model.modules():
                if isinstance(module, _BatchNorm):
                    module.train(True)

    @property
    def trainable_parameter_count(self) -> int:
        """Number of parameters with ``requires_grad=True`` in the model."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    @property
    def total_parameter_count(self) -> int:
        """Total number of parameters in the model."""
        return sum(p.numel() for p in self.model.parameters())

    def describe(self) -> str:
        """Return the single run-start summary line for this policy."""
        total = self.total_parameter_count
        trainable = self.trainable_parameter_count
        frozen = total - trainable
        pct = 100 * trainable / total if total else 0.0
        if self.policy.mode == "full":
            module_modes = "all modules train()"
            frozen_desc = "none"
        else:
            module_modes = "frozen modules eval() (BatchNorm stats and Dropout inactive), trainable modules train()"
            frozen_desc = ", ".join(self.frozen_group_names) if self.frozen_group_names else "everything else"
        batchnorm = (
            "enabled (frozen BatchNorm keeps updating running stats)"
            if self.policy.adapt_batchnorm
            else "disabled (frozen BatchNorm running stats are held fixed)"
        )
        if self.trainable_group_names:
            trainable_desc = ", ".join(self.trainable_group_names)
        elif self.frozen_group_names:
            trainable_desc = "everything else"
        else:
            trainable_desc = "whole model"
        return (
            f"Fine-tuning policy '{self.policy.mode}': trainable groups [{trainable_desc}], "
            f"frozen groups [{frozen_desc}]; {module_modes}; BatchNorm adaptation {batchnorm}; "
            f"{trainable:,} trainable / {frozen:,} frozen of {total:,} parameters ({pct:.1f}% trainable)."
        )


def _model_freezing_structure(policy: FinetunePolicy, model: nn.Module) -> dict[str, list[str]]:
    """Return the freezing structure to resolve group names against."""
    if policy.freezing_structure is not None:
        return dict(policy.freezing_structure)
    structure = getattr(model, "freezing_structure", None)
    if not structure:
        return {}
    return cast(dict[str, list[str]], structure)


def _resolve_policy(policy: FinetunePolicy, model: nn.Module) -> ResolvedFinetunePolicy:
    """Resolve a policy against a model (see :meth:`FinetunePolicy.resolve`)."""
    if policy.mode == "full":
        return ResolvedFinetunePolicy(
            policy=policy,
            model=model,
            steps=(((model,), True),),
            frozen_group_names=(),
            trainable_group_names=(),
        )

    structure = _model_freezing_structure(policy, model)
    if not structure:
        msg = (
            f"Fine-tuning policy '{policy.mode}' needs named module groups, but "
            f"{type(model).__name__} exposes no freezing_structure. Provide "
            "finetuning.policy.freezing_structure or use mode: full."
        )
        logger.error(msg)
        raise ValueError(msg)

    named_groups = policy.frozen_groups + policy.trainable_groups
    missing = [group for group in named_groups if group not in structure]
    if missing:
        msg = (
            f"Fine-tuning policy '{policy.mode}' requires group(s) {missing}, which "
            f"{type(model).__name__} does not define. Available groups: {sorted(structure)}."
        )
        logger.error(msg)
        raise ValueError(msg)

    if policy.frozen_groups:
        frozen_modules = tuple(resolve_group_modules(model, structure, list(policy.frozen_groups)))
        if not frozen_modules:
            msg = (
                f"Fine-tuning policy 'custom' frozen_groups {list(policy.frozen_groups)} matched no modules "
                f"in {type(model).__name__}. Available groups: {sorted(structure)}."
            )
            logger.error(msg)
            raise ValueError(msg)
        steps: list[tuple[tuple[nn.Module, ...], bool]] = [((model,), True), (frozen_modules, False)]
        if policy.trainable_groups:
            trainable_modules = tuple(resolve_group_modules(model, structure, list(policy.trainable_groups)))
            if not trainable_modules:
                msg = (
                    f"Fine-tuning policy 'custom' trainable_groups {list(policy.trainable_groups)} matched no modules "
                    f"in {type(model).__name__}. Available groups: {sorted(structure)}."
                )
                logger.error(msg)
                raise ValueError(msg)
            steps.append((trainable_modules, True))
        return ResolvedFinetunePolicy(
            policy=policy,
            model=model,
            steps=tuple(steps),
            frozen_group_names=policy.frozen_groups,
            trainable_group_names=policy.trainable_groups,
        )

    trainable_groups = policy.effective_trainable_groups
    missing = [group for group in trainable_groups if group not in structure]
    if missing:
        msg = (
            f"Fine-tuning policy '{policy.mode}' requires group(s) {missing}, which "
            f"{type(model).__name__} does not define. Available groups: {sorted(structure)}. "
            "Configure finetuning.policy.trainable_groups explicitly, or use mode: full."
        )
        logger.error(msg)
        raise ValueError(msg)

    trainable_modules = tuple(resolve_group_modules(model, structure, list(trainable_groups)))
    trainable_params = sum(sum(p.numel() for p in module.parameters()) for module in trainable_modules)
    if not trainable_modules or trainable_params == 0:
        msg = (
            f"Fine-tuning policy '{policy.mode}' resolved group(s) {list(trainable_groups)} to no trainable "
            f"parameters in {type(model).__name__}; refusing to freeze the entire model. Check the adapter "
            "configuration and the model's freezing_structure."
        )
        logger.error(msg)
        raise ValueError(msg)

    return ResolvedFinetunePolicy(
        policy=policy,
        model=model,
        steps=(((model,), False), (trainable_modules, True)),
        frozen_group_names=(),
        trainable_group_names=trainable_groups,
    )


def build_policy(finetuning_config: Mapping[str, Any]) -> FinetunePolicy:
    """Build the policy for a ``finetuning`` config section.

    Prefers the ``policy`` block (``finetune_policy`` config group). Falls back to the
    deprecated inline ``freezing`` block, and finally to ``full`` when neither is given.

    Args:
        finetuning_config: The ``finetuning`` section of a training config.

    Returns:
        The policy to apply.

    Raises:
        ValueError: If both ``policy`` and ``freezing`` are configured.
    """
    policy_config = finetuning_config.get("policy")
    freezing_config = finetuning_config.get("freezing")

    if policy_config and freezing_config:
        msg = (
            "finetuning.policy and the deprecated finetuning.freezing are both set. "
            "Keep finetuning.policy and remove finetuning.freezing."
        )
        logger.error(msg)
        raise ValueError(msg)

    if policy_config:
        return FinetunePolicy.from_config(policy_config)
    if freezing_config:
        return FinetunePolicy.from_legacy_freezing_config(freezing_config)

    logger.warning("No finetuning.policy configured - defaulting to mode 'full' (whole model trainable).")
    return FinetunePolicy(mode="full")
