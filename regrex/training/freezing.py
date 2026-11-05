"""
Layer freezing utilities for finetuning.

Provides named-group freezing based on model metadata. Models define their
freezing_structure (mapping group names to module paths), and configs specify
which groups to freeze/unfreeze.

Example config:
    freezing:
      freeze_groups: [backbone, transformer]
      # OR
      unfreeze_groups: [head]
"""

from typing import Any, cast

import torch.nn as nn

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def freeze_params(module: nn.Module) -> None:
    """
    Freeze all parameters in a module.

    Args:
        module: PyTorch module to freeze
    """
    for param in module.parameters():
        param.requires_grad = False


def unfreeze_params(module: nn.Module) -> None:
    """
    Unfreeze all parameters in a module.

    Args:
        module: PyTorch module to unfreeze
    """
    for param in module.parameters():
        param.requires_grad = True


def _resolve_module_paths(
    model: nn.Module,
    freezing_structure: dict[str, list[str]],
    group_names: list[str],
) -> list[nn.Module]:
    """
    Resolve group names to actual modules using freezing_structure metadata.

    Args:
        model: Model instance
        freezing_structure: Dict mapping group names to module path patterns
        group_names: List of group names to resolve

    Returns:
        List of modules corresponding to the groups
    """
    modules = []

    for group_name in group_names:
        if group_name not in freezing_structure:
            msg = (
                f"Group '{group_name}' not found in model's freezing_structure. "
                f"Available groups: {list(freezing_structure.keys())}"
            )
            logger.error(msg)
            raise ValueError(msg)

        patterns = freezing_structure[group_name]
        if isinstance(patterns, str):
            patterns = [patterns]
        else:
            patterns = list(patterns)

        # Find all modules matching the patterns
        for pattern in patterns:
            # Try exact attribute lookup first
            try:
                module = model
                for part in pattern.split("."):
                    module = getattr(module, part)
                modules.append(module)
                logger.debug(f"Resolved group '{group_name}' pattern '{pattern}' to module")
                continue
            except AttributeError:
                pass

            # Try as prefix match against all module names.
            # Matches the module itself (name == pattern) and all its submodules
            # (name.startswith(pattern + ".")).  Using a substring/regex search
            # here would overmatch — e.g. "model" would also hit "base_model".
            matched = False
            for name, module in model.named_modules():
                if name == pattern or name.startswith(pattern + "."):
                    modules.append(module)
                    matched = True
                    logger.debug(f"Resolved group '{group_name}' pattern '{pattern}' to '{name}'")

            if not matched:
                logger.warning(f"Pattern '{pattern}' from group '{group_name}' did not match any modules")

    return modules


def freeze_named_groups(
    model: nn.Module,
    groups_to_freeze: list[str],
    freezing_structure: dict[str, list[str]] | None = None,
) -> None:
    """
    Freeze specific named component groups in a model.

    Args:
        model: Model instance
        groups_to_freeze: List of group names to freeze (e.g., ["backbone", "transformer"])
        freezing_structure: Dict mapping group names to module paths. If None,
                           will try to use model.freezing_structure attribute.

    Example:
        >>> freeze_named_groups(model, ["backbone", "transformer"])
        # Freezes all modules in backbone and transformer groups
    """
    if freezing_structure is None:
        if not hasattr(model, "freezing_structure"):
            raise ValueError(
                f"Model {type(model).__name__} does not have freezing_structure attribute "
                f"and no freezing_structure was provided"
            )
        freezing_structure = cast(dict[str, list[str]], model.freezing_structure)

    modules = _resolve_module_paths(model, freezing_structure, groups_to_freeze)

    frozen_params = 0
    for module in modules:
        freeze_params(module)
        frozen_params += sum(p.numel() for p in module.parameters())

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Froze {len(modules)} module groups ({groups_to_freeze}): "
        f"{frozen_params:,} / {total_params:,} parameters "
        f"({100 * frozen_params / total_params:.1f}%)"
    )


def unfreeze_named_groups(
    model: nn.Module,
    groups_to_unfreeze: list[str],
    freezing_structure: dict[str, list[str]] | None = None,
) -> None:
    """
    Unfreeze specific named component groups in a model.

    Args:
        model: Model instance
        groups_to_unfreeze: List of group names to unfreeze
        freezing_structure: Dict mapping group names to module paths. If None,
                           will try to use model.freezing_structure attribute.
    """
    if freezing_structure is None:
        if not hasattr(model, "freezing_structure"):
            raise ValueError(
                f"Model {type(model).__name__} does not have freezing_structure attribute "
                f"and no freezing_structure was provided"
            )
        freezing_structure = cast(dict[str, list[str]], model.freezing_structure)

    modules = _resolve_module_paths(model, freezing_structure, groups_to_unfreeze)

    unfrozen_params = 0
    for module in modules:
        unfreeze_params(module)
        unfrozen_params += sum(p.numel() for p in module.parameters())

    logger.info(f"Unfroze {len(modules)} module groups ({groups_to_unfreeze}): {unfrozen_params:,} parameters")


def freeze_all_except_groups(
    model: nn.Module,
    groups_to_keep: list[str],
    freezing_structure: dict[str, list[str]] | None = None,
) -> None:
    """
    Freeze entire model except specific named groups.

    Args:
        model: Model instance
        groups_to_keep: List of group names to keep trainable
        freezing_structure: Dict mapping group names to module paths. If None,
                           will try to use model.freezing_structure attribute.

    Example:
        >>> freeze_all_except_groups(model, ["head"])
        # Freezes everything except the head
    """
    # First freeze everything
    freeze_params(model)
    logger.info("Froze all model parameters")

    # Then unfreeze specified groups
    unfreeze_named_groups(model, groups_to_keep, freezing_structure)


def set_train_modes(model: nn.Module, inherited: bool = True) -> None:
    """Put each submodule in train or eval mode according to whether it is trainable.

    A module with parameters trains when any of them requires grad, so frozen BatchNorm
    keeps its running statistics and frozen blocks run their Dropout as at inference.
    A module without parameters (Dropout, activations, pooling) follows its parent when
    the parent is wholly trainable or wholly frozen, and is put in eval under a partially
    frozen parent, where it cannot be attributed to the trainable part. Call it after
    changing ``requires_grad``; ``model.train()`` alone would put frozen modules back in
    train mode.

    Args:
        model: Module to update in place.
        inherited: Mode for a parameterless ``model``.
    """
    flags = {p.requires_grad for p in model.parameters()}
    model.training = True in flags if flags else inherited
    child_mode = model.training and flags != {True, False}
    for child in model.children():
        set_train_modes(child, child_mode)


def apply_run_freezing(model: nn.Module, freezing_config: dict[str, Any] | None) -> None:
    """Make *model* trainable exactly as one run's *freezing_config* says, whatever it was before.

    Every parameter is unfrozen first: a model loaded from a checkpoint keeps the
    ``requires_grad`` flags of the run that saved it, and a live model those of its last run.
    ``None`` or an empty config leaves the whole model trainable.
    """
    unfreeze_params(model)
    if freezing_config:
        apply_freezing_config(model, freezing_config)
    else:
        logger.info("No freezing config: every parameter is trainable")


def apply_freezing_config(model: nn.Module, freezing_config: dict[str, Any]) -> None:
    """
    Apply freezing configuration to a model.

    Config can specify either freeze_groups or unfreeze_groups (not both).

    Args:
        model: Model instance
        freezing_config: Dict with keys:
            - freeze_groups: list of groups to freeze (rest stay trainable)
            - unfreeze_groups: list of groups to unfreeze (rest frozen)
            - freezing_structure: optional override for model's freezing_structure

    Example:
        >>> freezing_config = {
        ...     "freeze_groups": ["backbone", "transformer"],
        ... }
        >>> apply_freezing_config(model, freezing_config)
    """
    freeze_groups = freezing_config.get("freeze_groups")
    unfreeze_groups = freezing_config.get("unfreeze_groups")
    freezing_structure = freezing_config.get("freezing_structure")

    if freeze_groups and unfreeze_groups:
        raise ValueError("Cannot specify both freeze_groups and unfreeze_groups. Use one or the other.")

    if not freeze_groups and not unfreeze_groups:
        logger.warning("No freeze_groups or unfreeze_groups specified in freezing_config")
        return

    if freeze_groups:
        freeze_named_groups(model, freeze_groups, freezing_structure)
    elif unfreeze_groups:
        freeze_all_except_groups(model, unfreeze_groups, freezing_structure)
