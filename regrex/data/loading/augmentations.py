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

from regrex.utils.crop_geometry import center_crop_bins_to_bp, center_crop_bounds
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import reverse_complement

if TYPE_CHECKING:
    import zarr

    from regrex.data.loading.zarr_dataset import SingleSpecieDataset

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


class Cropper(Augmentation):
    """Selects the model-input window from the stored (possibly `shift_pad`-widened) sequence.

    Exactly one cropper runs first in every pipeline (`build_augmentations` enforces
    this and the dataset injects a `CenterCrop` by default), so later augmentations —
    reverse-complement, and future base-masking or mutation — always operate on the
    final input-length window and never touch flanking bases that get cropped away.
    """

    def __init__(self) -> None:
        self.shift_pad = 0
        self.input_length: int | None = None

    def validate(self, dataset: "SingleSpecieDataset") -> None:
        self.shift_pad = dataset.shift_pad
        self.input_length = dataset.input_length

    def _crop(self, seq: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Crop the length-``input_length`` window at ``shift_pad + offset`` along dim 0.

        Works for both integer-encoded ``(L_wide,)`` and one-hot ``(L_wide, 4)`` seqs
        (dim 0 is the sequence axis in either layout).
        """
        if self.input_length is None:
            msg = "Cropper.validate must be called before cropping"
            logger.error(msg)
            raise RuntimeError(msg)
        start = self.shift_pad + offset
        return seq[start : start + self.input_length]


@register_augmentation
class CenterCrop(Cropper):
    """Deterministically crop the central input-length window (offset 0); the default cropper."""

    name = "center_crop"

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        sample["seq"] = self._crop(sample["seq"])
        if "content_mask" in sample:
            sample["content_mask"] = self._crop(sample["content_mask"])
        return sample


@register_augmentation
class ReverseComplement(Augmentation):
    """Reverse-complement sequence and target bins, requiring a symmetric binned target span."""

    name = "reverse_complement"

    def __init__(self, p: float = 0.5):
        if not (0.0 <= p <= 1.0):
            msg = f"ReverseComplement p={p} must be in [0, 1]"
            logger.error(msg)
            raise ValueError(msg)
        self.p = p
        self.strand_pair: torch.Tensor | None = None

    @staticmethod
    def _lookup_strand_pair(dataset: "SingleSpecieDataset") -> object | None:
        """Find track_strand_pair on the selected array, then the source array, then the group.

        A published derived array may omit the attr even for stranded tracks. Because array
        selection guarantees a derived array shares the source track order (see
        ``resolve_target_array``), the source/group metadata still applies, so fall back to it
        rather than silently disabling strand swapping.
        """
        group = cast("zarr.Group", dataset.specie_group)
        holders: list[zarr.Array | zarr.Group] = [dataset.targets]
        if "target" in group:
            holders.append(cast("zarr.Array", group["target"]))
        holders.append(group)
        for holder in holders:
            raw = holder.attrs.get("track_strand_pair")
            if raw is not None:
                return raw
        return None

    def validate(self, dataset: "SingleSpecieDataset") -> None:
        """Reject asymmetric target spans and cache optional track-pairing metadata."""
        targets = dataset.targets
        # Derived targets can omit geometry attrs; their source defines the bin grid.
        group = cast("zarr.Group", dataset.specie_group)
        source = group["target"] if "target" in group else targets
        bin_size = targets.attrs.get("bin_size", source.attrs.get("bin_size"))
        target_mode = targets.attrs.get("target_mode", source.attrs.get("target_mode"))
        target_alignment = targets.attrs.get("target_alignment", source.attrs.get("target_alignment"))
        if self.p > 0 and bin_size is None and target_mode != "bed_region":
            logger.warning(
                "[%s] target array declares no 'bin_size', so ReverseComplement cannot verify that the target "
                "span is symmetric within input_length=%d; assuming the %d target bins span the whole input. "
                "Publish 'bin_size'/'target_mode' on the target array to make this check explicit.",
                getattr(dataset, "species", "?"),
                dataset.input_length,
                targets.shape[1],
            )
        if self.p > 0 and bin_size is not None and target_mode != "bed_region":
            if isinstance(bin_size, bool) or not isinstance(bin_size, int) or bin_size < 1:
                msg = f"ReverseComplement requires a positive integer target bin_size, got {bin_size!r}."
                logger.error(msg)
                raise ValueError(msg)
            if target_alignment == "bp_centered":
                start, end = center_crop_bounds(dataset.input_length, bin_size * targets.shape[1])
            else:
                start, end = center_crop_bins_to_bp(dataset.input_length, bin_size, targets.shape[1])
            if start != dataset.input_length - end:
                msg = (
                    f"ReverseComplement cannot align an asymmetric central target span [{start}, {end}) "
                    f"within input_length={dataset.input_length}. Reversing the stored bins would misalign "
                    "labels and target_mask. Disable reverse_complement (or set p=0), or rebuild with "
                    "equal left/right target margins; extra reverse-strand target bins are not stored."
                )
                logger.error(msg)
                raise ValueError(msg)
        raw_strand_pair = self._lookup_strand_pair(dataset)
        if raw_strand_pair is None:
            self.strand_pair = None
            return

        strand_pair = torch.as_tensor(raw_strand_pair, dtype=torch.long)
        num_tracks = targets.shape[-1]
        if strand_pair.ndim != 1 or strand_pair.numel() != num_tracks:
            msg = (
                "track_strand_pair must contain one index per target track; "
                f"expected {num_tracks}, got shape {tuple(strand_pair.shape)}"
            )
            logger.error(msg)
            raise ValueError(msg)
        if torch.any((strand_pair < 0) | (strand_pair >= num_tracks)):
            msg = f"track_strand_pair indices must be in [0, {num_tracks - 1}]"
            logger.error(msg)
            raise ValueError(msg)
        if not torch.equal(strand_pair[strand_pair], torch.arange(num_tracks)):
            msg = "track_strand_pair must map every track to itself or a reciprocal partner"
            logger.error(msg)
            raise ValueError(msg)
        track_indices = getattr(dataset, "track_indices", None)
        if track_indices is not None:
            local_indices = {stored: local for local, stored in enumerate(track_indices)}
            missing = [stored for stored in track_indices if int(strand_pair[stored]) not in local_indices]
            if missing and self.p > 0:
                msg = (
                    "ReverseComplement selection must contain both tracks of every strand pair; "
                    f"selected stored tracks {missing[:5]} have partners outside the selection. "
                    "Select their partners too, or disable reverse_complement."
                )
                logger.error(msg)
                raise ValueError(msg)
            if missing:
                self.strand_pair = None
                return
            strand_pair = torch.tensor([local_indices[int(strand_pair[i])] for i in track_indices])
        self.strand_pair = strand_pair

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Reverse-complement a sample with target shape (output_bins, C) when sampled."""
        if torch.rand(1).item() < self.p:
            sample["seq"] = reverse_complement(sample["seq"])
            target = sample["target"].flip(0)
            if self.strand_pair is not None:
                target = target.index_select(-1, self.strand_pair)
            sample["target"] = target
            if "content_mask" in sample:
                sample["content_mask"] = sample["content_mask"].flip(0)
            if "target_mask" in sample:
                sample["target_mask"] = sample["target_mask"].flip(0)
            sample["reverse_complemented"] = True
        return sample


@register_augmentation
class StochasticShift(Cropper):
    """Crop the stored (`shift_pad`-widened) window at a randomly sampled offset, favoring center.

    `validate` reads `shift_pad`/`input_length` off the dataset: it disables shifting
    (with a warning) when the zarr store has no flank (`shift_pad=0`), or raises if
    `max_shift` exceeds the stored flank.
    """

    name = "stochastic_shift"

    def __init__(self, max_shift: int = 3, p_no_shift: float = 0.25):
        super().__init__()
        self.max_shift = max_shift
        self.p_no_shift = p_no_shift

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

        if self.max_shift > dataset.shift_pad:
            if dataset.shift_pad == 0:
                logger.warning(
                    f"[{species}] Requested max_shift={self.max_shift} but stored shift_pad=0; "
                    "disabling shift augmentation (max_shift=0). Rebuild the zarr dataset with shift_pad>0 "
                    "to enable stochastic shifting."
                )
                self.max_shift = 0
            else:
                msg = (
                    f"[{species}] max_shift={self.max_shift} exceeds stored shift_pad={dataset.shift_pad}; "
                    "rebuild the zarr dataset with a larger shift_pad to use this max_shift"
                )
                logger.error(msg)
                raise ValueError(msg)

        super().validate(dataset)

    def _sample_shift(self) -> int:
        """Draw a crop shift favoring 0; nonzero offsets are otherwise uniform."""
        if self.max_shift == 0 or torch.rand(1).item() < self.p_no_shift:
            return 0
        offset = int(torch.randint(1, self.max_shift + 1, (1,)).item())
        return offset if torch.rand(1).item() < 0.5 else -offset

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        shift = self._sample_shift()
        sample["seq"] = self._crop(sample["seq"], shift)
        if "content_mask" in sample:
            sample["content_mask"] = self._crop(sample["content_mask"], shift)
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
        Freshly constructed `Augmentation` instances. At most one `Cropper` is
        allowed; when present it is moved to the front, since cropping selects the
        model-input window and must precede every other augmentation. Order among
        the non-cropper augmentations is preserved from the spec.

    Raises:
        ValueError: On an unknown augmentation name, a multi-key mapping entry, or
            more than one cropper in the spec.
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

    croppers = [aug for aug in augmentations if isinstance(aug, Cropper)]
    if len(croppers) > 1:
        names = [c.name for c in croppers]
        msg = f"At most one cropper allowed in an augmentation pipeline, got {names}"
        logger.error(msg)
        raise ValueError(msg)
    if croppers:
        # Cropping selects the model-input window; it must run before every other
        # augmentation so they never touch bases that get cropped away.
        cropper = croppers[0]
        augmentations = [cropper, *[aug for aug in augmentations if aug is not cropper]]

    return augmentations
