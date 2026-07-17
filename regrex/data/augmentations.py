"""
Composable sequence/target augmentations for zarr-backed datasets.

Configured as an ordered YAML list where each entry is either a bare augmentation
name or a single-key mapping of name to its params, e.g.::

    augmentations:
      - reverse_complement
      - stochastic_shift:
          max_shift: 4
          p_no_shift: 0.25

Not zarr-specific: any dataset that hands a ``{"seq": ..., "target": ...}`` sample
through `build_augmentations`'s output can reuse this.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch
from omegaconf import OmegaConf

from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import reverse_complement

if TYPE_CHECKING:
    from regrex.data.zarr_dataset import SingleSpecieDataset

logger = setup_logger(__name__)

# Registry + decorator defined first — @register_augmentation must exist before the
# classes below use it, or Python raises NameError at import time.
AUGMENTATION_REGISTRY: dict[str, type["Augmentation"]] = {}


def register_augmentation(cls: type["Augmentation"]) -> type["Augmentation"]:
    """Register an `Augmentation` subclass under its `name` so the factory finds it by YAML key."""
    AUGMENTATION_REGISTRY[cls.name] = cls
    return cls


class Augmentation(ABC):
    """Base class for a single augmentation step.

    Bundles its own params (`__init__`), a dataset-feasibility check (`validate`),
    and how to apply it to a sample (`__call__`).
    """

    name: str  # registry key; must match the YAML entry

    def validate(self, dataset: "SingleSpecieDataset") -> None:  # noqa: B027
        """Check this augmentation is possible on `dataset`; warn or raise. Default: no-op."""

    @abstractmethod
    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Apply this augmentation to a sample dict (``{"seq", "target", ...}``) and return it."""


@register_augmentation
class ReverseComplement(Augmentation):
    """Randomly reverse-complement the sequence and flip the target's bin axis to match."""

    name = "reverse_complement"

    def __init__(self, p: float = 0.5):
        if not (0.0 <= p <= 1.0):
            msg = f"ReverseComplement p={p} must be in [0, 1]"
            logger.error(msg)
            raise ValueError(msg)
        self.p = p

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if torch.rand(1).item() < self.p:
            sample["seq"] = reverse_complement(sample["seq"])
            sample["target"] = sample["target"].flip(0)
            sample["reverse_complemented"] = True
        return sample


@register_augmentation
class StochasticShift(Augmentation):
    """Crop the stored (possibly `shift_pad`-widened) window at a randomly sampled offset.

    `validate` reads `shift_pad`/`input_length` off the dataset: it disables shifting
    (with a warning) when the zarr store has no flank (`shift_pad=0`), or raises if
    `max_shift` exceeds the stored flank.
    """

    name = "stochastic_shift"

    def __init__(self, max_shift: int = 3, p_no_shift: float = 0.25):
        self.max_shift = max_shift
        self.p_no_shift = p_no_shift
        self.shift_pad = 0
        self.input_length: int | None = None

    def validate(self, dataset: "SingleSpecieDataset") -> None:
        species = getattr(dataset, "species", "?")
        if self.max_shift < 0:
            msg = f"[{species}] max_shift={self.max_shift} must be >= 0"
            logger.error(msg)
            raise ValueError(msg)
        if not (0.0 <= self.p_no_shift <= 1.0):
            msg = f"[{species}] p_no_shift={self.p_no_shift} must be in [0, 1]"
            logger.error(msg)
            raise ValueError(msg)

        shift_pad = dataset.shift_pad
        if self.max_shift > shift_pad:
            if shift_pad == 0:
                logger.warning(
                    f"[{species}] Requested max_shift={self.max_shift} but stored shift_pad=0; "
                    "disabling shift augmentation (max_shift=0). Rebuild the zarr dataset with shift_pad>0 "
                    "to enable stochastic shifting."
                )
                self.max_shift = 0
            else:
                msg = (
                    f"[{species}] max_shift={self.max_shift} exceeds stored shift_pad={shift_pad}; "
                    "rebuild the zarr dataset with a larger shift_pad to use this max_shift"
                )
                logger.error(msg)
                raise ValueError(msg)

        self.shift_pad = shift_pad
        self.input_length = dataset.input_length

    def _sample_shift(self) -> int:
        """Draw a crop shift favoring 0; nonzero offsets are otherwise uniform."""
        if self.max_shift == 0 or torch.rand(1).item() < self.p_no_shift:
            return 0
        offset = int(torch.randint(1, self.max_shift + 1, (1,)).item())
        return offset if torch.rand(1).item() < 0.5 else -offset

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        shift = self._sample_shift()
        crop_start = self.shift_pad + shift
        sample["seq"] = sample["seq"][crop_start : crop_start + self.input_length]
        sample["shift"] = shift
        return sample


def build_augmentations(spec: Sequence[str | Mapping | Augmentation] | None) -> list[Augmentation]:
    """Turn a YAML-friendly augmentation spec into `Augmentation` instances.

    Args:
        spec: Ordered list of entries. Each entry is a bare name (e.g.
            ``"reverse_complement"``), a single-key mapping of name to its params
            (e.g. ``{"stochastic_shift": {"max_shift": 4}}``), or an already-built
            `Augmentation` instance (passed through unchanged). Hydra/OmegaConf
            `ListConfig`/`DictConfig` entries are normalized to plain Python.
            ``None`` returns an empty list.

    Returns:
        Freshly constructed `Augmentation` instances, in spec order.
    """
    if spec is None:
        return []
    entries = cast("Sequence[Any]", OmegaConf.to_container(spec, resolve=True) if OmegaConf.is_config(spec) else spec)

    augmentations: list[Augmentation] = []
    for entry in entries:
        if isinstance(entry, Augmentation):
            augmentations.append(entry)
            continue

        params: dict[str, Any]
        if isinstance(entry, str):
            name, params = entry, {}
        else:
            entry_dict = dict(entry)
            if len(entry_dict) != 1:
                msg = f"Augmentation mapping entries must have exactly one key, got: {entry_dict}"
                logger.error(msg)
                raise ValueError(msg)
            ((name, raw_params),) = entry_dict.items()
            params = dict(raw_params) if raw_params else {}

        if name not in AUGMENTATION_REGISTRY:
            valid = sorted(AUGMENTATION_REGISTRY)
            msg = f"Unknown augmentation {name!r}; valid options: {valid}"
            logger.error(msg)
            raise ValueError(msg)

        augmentations.append(AUGMENTATION_REGISTRY[name](**params))

    return augmentations
