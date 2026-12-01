"""Shared, explicit kernel L2 terms for training objectives."""

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import NoReturn

import torch
from torch import nn

from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


class KernelL2:
    """Training-owned L2 coefficients; never registers or retains model parameters."""

    def __init__(self, config: Mapping[str, object] | None = None) -> None:
        config = {} if config is None else config
        if not isinstance(config, Mapping) or set(config) - {"l2"}:
            self._invalid("regularization must be a mapping containing only 'l2'.")
        coefficients = config.get("l2", {})
        if not isinstance(coefficients, Mapping):
            self._invalid("regularization.l2 must map kernel group names to non-negative coefficients.")
        self.coefficients: dict[str, float] = {}
        for group, value in coefficients.items():
            if (
                not isinstance(group, str)
                or not isinstance(value, Real)
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
            ):
                self._invalid(f"regularization.l2.{group} must be finite and non-negative, got {value!r}.")
            self.coefficients[group] = float(value)

    @staticmethod
    def _invalid(message: str) -> NoReturn:
        logger.error(message)
        raise ValueError(message)

    def _kernels(self, model: BaseModel) -> list[tuple[str, str | None, nn.Parameter]]:
        groups = model.regularization_groups
        unsupported = {group for group, value in self.coefficients.items() if value} - groups.keys()
        if unsupported:
            self._invalid(
                f"{type(model).__name__} does not declare L2 groups {sorted(unsupported)}; "
                f"use {sorted(groups)} or disable those coefficients."
            )
        kernels: list[tuple[str, str | None, nn.Parameter]] = []
        seen: dict[int, tuple[str, str | None]] = {}
        populated: set[str] = set()
        for group, selections in groups.items():
            for selection in selections:
                for path in selection.paths:
                    try:
                        root = model.get_submodule(path)
                    except AttributeError as exc:
                        message = f"Invalid L2 module path {path!r} in {type(model).__name__} group {group!r}."
                        logger.error(message)
                        raise ValueError(message) from exc
                    for child_path, layer in root.named_modules():
                        name = ".".join(part for part in (path, child_path) if part)
                        if any(name == excluded or name.startswith(f"{excluded}.") for excluded in selection.exclude):
                            continue
                        if not isinstance(layer, selection.module_types):
                            continue
                        weight = getattr(layer, "weight", None)
                        if not isinstance(weight, nn.Parameter):
                            self._invalid(f"L2 kernel {name}.weight must be a Parameter.")
                        owner = (group, selection.species)
                        previous = seen.get(id(weight))
                        if previous is not None:
                            if previous != owner:
                                self._invalid(f"L2 kernel {name}.weight belongs to conflicting groups or heads.")
                            continue
                        seen[id(weight)] = owner
                        populated.add(group)
                        kernels.append((group, selection.species, weight))
        empty = {group for group, value in self.coefficients.items() if value} - populated
        if empty:
            self._invalid(f"L2 groups {sorted(empty)} select no kernels; correct the model's declarations.")
        return kernels

    def validate(self, model: BaseModel) -> None:
        """Check enabled groups against the final model before training."""
        if any(self.coefficients.values()):
            self._kernels(model)

    def __call__(self, model: BaseModel, *, species: Sequence[str] | None = None) -> torch.Tensor:
        """Count shared kernels once and average the heads contributing to the objective."""
        reference = next(model.parameters(), None)
        penalty = torch.zeros(()) if reference is None else reference.new_zeros(())
        if penalty.dtype in (torch.float16, torch.bfloat16):
            penalty = penalty.float()
        if not any(self.coefficients.values()):
            return penalty
        kernels = self._kernels(model)
        heads = {owner for _, owner, _ in kernels if owner is not None}
        active = heads if species is None else set(species)
        if species is not None and (not active or (heads and active - heads)):
            self._invalid(f"L2 species must select nonempty model heads from {sorted(heads)}, got {species}.")
        for group, owner, weight in kernels:
            coefficient = self.coefficients.get(group, 0.0)
            if not coefficient or (owner is not None and owner not in active):
                continue
            if owner is not None:
                coefficient /= len(active)
            kernel = weight.float() if weight.dtype in (torch.float16, torch.bfloat16) else weight
            penalty = penalty + coefficient * kernel.square().sum()
        return penalty
