"""Resolved per-species target views.

A :class:`TargetView` is the single, frozen answer to "what targets does this run
actually deliver for this species?". It *joins* facts that already exist -- the selected
target array, the dataset's authoritative track names, the stored target space, the
runtime :class:`~regrex.data.target_processing.TargetPipeline`, and the dataset geometry
-- rather than duplicating or re-deriving them.

The view deliberately keeps two things apart:

* :class:`TargetGeometry` -- shapes only (input length, stored target bins, bin size,
  track count). Geometry says nothing about *values*.
* the target-space section (``stored_space`` / ``effective_space`` / fingerprints) --
  what the values mean. Unknown stays explicitly ``None``; it is never guessed.

Views are resolved from the datamodule by :func:`resolve_target_views`, which is the one
resolution path. Callers compare a view against a model with
:func:`regrex.data.compatibility.check_compatibility`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import zarr

from regrex.data.target_processing import TargetPipeline
from regrex.data.target_storage import (
    TargetMaterializationRecord,
    get_materialization_registry,
    stored_target_output_space,
    validate_runtime_pipeline_space,
)
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from regrex.data.zarr_dataset import SingleSpecieDataset

logger = setup_logger(__name__)

TARGET_VIEW_SCHEMA_VERSION = 2

#: Inverse fidelity of a pipeline with no stages: the stored targets *are* the targets.
IDENTITY_FIDELITY = "identity"

#: Ordered weakest-wins ranking of stage ``inverse_kind`` values.
_FIDELITY_ORDER: tuple[str, ...] = ("exact", "approximate", "lossy", "unavailable")


def _canonical_json(value: object) -> str:
    """Serialize a view deterministically for fingerprinting."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _require_int(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"TargetGeometry.{field} must be an int, got {type(value).__name__}"
        logger.error(msg)
        raise TypeError(msg)
    return value


@dataclass(frozen=True, slots=True)
class TargetGeometry:
    """Shapes the model and the data must agree on, independent of target meaning.

    Attributes:
        input_length: Model-input width in bp the dataset delivers per sample (``L``).
        stored_target_bins: Target bins stored per sample, before any central crop.
        num_tracks: Size of the target ``C`` axis.
        bin_size: Base pairs per stored target bin, or ``None`` when the store records
            none (legacy stores and per-region targets).
        shift_pad: Flank in bp stored on each side of the model-input window.
    """

    input_length: int
    stored_target_bins: int
    num_tracks: int
    bin_size: int | None = None
    shift_pad: int = 0

    def __post_init__(self) -> None:
        for field in ("input_length", "stored_target_bins", "num_tracks", "shift_pad"):
            value = _require_int(getattr(self, field), field)
            if value < 0 or (field != "shift_pad" and value == 0):
                msg = f"TargetGeometry.{field} must be positive, got {value}"
                logger.error(msg)
                raise ValueError(msg)
        if self.bin_size is not None:
            bin_size = _require_int(self.bin_size, "bin_size")
            if bin_size < 1:
                msg = f"TargetGeometry.bin_size must be >= 1, got {bin_size}"
                logger.error(msg)
                raise ValueError(msg)

    @property
    def stored_target_length_bp(self) -> int | None:
        """Stored target span in bp, or ``None`` when ``bin_size`` is unknown."""
        return None if self.bin_size is None else self.stored_target_bins * self.bin_size

    def to_dict(self) -> dict[str, object]:
        """JSON-compatible geometry record."""
        return {
            "input_length": self.input_length,
            "stored_target_bins": self.stored_target_bins,
            "num_tracks": self.num_tracks,
            "bin_size": self.bin_size,
            "shift_pad": self.shift_pad,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TargetGeometry:
        """Rebuild geometry from :meth:`to_dict` output."""
        bin_size = value.get("bin_size")
        return cls(
            input_length=_require_int(value["input_length"], "input_length"),
            stored_target_bins=_require_int(value["stored_target_bins"], "stored_target_bins"),
            num_tracks=_require_int(value["num_tracks"], "num_tracks"),
            bin_size=None if bin_size is None else _require_int(bin_size, "bin_size"),
            shift_pad=_require_int(value.get("shift_pad", 0), "shift_pad"),
        )


@dataclass(frozen=True, slots=True)
class TargetView:
    """What one species' targets are, after selection and runtime processing.

    Attributes:
        species: Species/head name this view describes.
        target_array: Name of the selected Zarr target array.
        track_names: Ordered track names on the target ``C`` axis.
        track_names_authoritative: ``False`` when ``track_names`` are fabricated
            positional placeholders (legacy stores without ``celltype_names``); such
            names must never be treated as a track contract.
        stored_space: Space of the values as stored, or ``None`` when unrecorded.
        effective_space: Space the training/evaluation loop actually sees, i.e. the
            runtime pipeline's output space, or ``stored_space`` when no pipeline runs.
            ``None`` means unknown.
        pipeline_fingerprint: Fingerprint of the runtime pipeline, or ``None``.
        processing_fingerprint: Fingerprint of the *effective* processing recipe that
            produced the values this run sees, wherever that processing happened: the
            runtime pipeline for the lazy route, the published record's pipeline
            fingerprint for a materialized array, and their composition when a runtime
            pipeline runs on top of a materialized array. This is the field that decides
            scientific equivalence; ``None`` means unknown.
        materialization_fingerprint: Fingerprint of the published materialization *artifact*
            the selected array came from, or ``None`` for the source array. It identifies
            the storage arrangement, not the science, and is compared separately.
        geometry: Shape facts needed for compatibility.
        inverse_fidelity: Weakest ``inverse_kind`` across the runtime pipeline's stages,
            or :data:`IDENTITY_FIDELITY` when no pipeline runs.
        schema_version: Version of this record's layout.
    """

    species: str
    target_array: str
    track_names: tuple[str, ...]
    geometry: TargetGeometry
    track_names_authoritative: bool = True
    stored_space: str | None = None
    effective_space: str | None = None
    pipeline_fingerprint: str | None = None
    processing_fingerprint: str | None = None
    materialization_fingerprint: str | None = None
    inverse_fidelity: str = IDENTITY_FIDELITY
    schema_version: int = TARGET_VIEW_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.species:
            msg = "TargetView.species must not be empty"
            logger.error(msg)
            raise ValueError(msg)
        if not self.track_names:
            msg = "TargetView.track_names must contain at least one track"
            logger.error(msg)
            raise ValueError(msg)
        if len(self.track_names) != self.geometry.num_tracks:
            msg = (
                f"TargetView.track_names has {len(self.track_names)} names but geometry "
                f"declares C={self.geometry.num_tracks}"
            )
            logger.error(msg)
            raise ValueError(msg)
        if self.inverse_fidelity not in {IDENTITY_FIDELITY, *_FIDELITY_ORDER}:
            msg = f"TargetView.inverse_fidelity {self.inverse_fidelity!r} is not a known fidelity"
            logger.error(msg)
            raise ValueError(msg)

    def to_dict(self) -> dict[str, object]:
        """JSON-compatible record of the whole view."""
        return {
            "schema_version": self.schema_version,
            "species": self.species,
            "target_array": self.target_array,
            "track_names": list(self.track_names),
            "track_names_authoritative": self.track_names_authoritative,
            "geometry": self.geometry.to_dict(),
            "target_space": {
                "stored": self.stored_space,
                "effective": self.effective_space,
                "pipeline_fingerprint": self.pipeline_fingerprint,
                "processing_fingerprint": self.processing_fingerprint,
                "materialization_fingerprint": self.materialization_fingerprint,
                "inverse_fidelity": self.inverse_fidelity,
            },
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TargetView:
        """Rebuild a view from :meth:`to_dict` output.

        Raises:
            ValueError: If the record's schema version is not supported.
        """
        schema_version = _require_int(value.get("schema_version", 0), "schema_version")
        if schema_version != TARGET_VIEW_SCHEMA_VERSION:
            msg = f"unsupported target view schema_version={schema_version}; expected {TARGET_VIEW_SCHEMA_VERSION}"
            logger.error(msg)
            raise ValueError(msg)
        space = cast("Mapping[str, object]", value.get("target_space", {}))

        def optional_str(key: str) -> str | None:
            item = space.get(key)
            return None if item is None else str(item)

        return cls(
            species=str(value["species"]),
            target_array=str(value["target_array"]),
            track_names=tuple(str(name) for name in cast("Sequence[object]", value["track_names"])),
            geometry=TargetGeometry.from_dict(cast("Mapping[str, object]", value["geometry"])),
            track_names_authoritative=bool(value.get("track_names_authoritative", True)),
            stored_space=optional_str("stored"),
            effective_space=optional_str("effective"),
            pipeline_fingerprint=optional_str("pipeline_fingerprint"),
            processing_fingerprint=optional_str("processing_fingerprint"),
            materialization_fingerprint=optional_str("materialization_fingerprint"),
            inverse_fidelity=str(space.get("inverse_fidelity", IDENTITY_FIDELITY)),
            schema_version=schema_version,
        )

    @property
    def fingerprint(self) -> str:
        """Stable SHA-256 fingerprint of the view's content."""
        return hashlib.sha256(_canonical_json(self.to_dict()).encode()).hexdigest()

    def describe(self) -> str:
        """One-line human-readable summary."""
        tracks = f"{len(self.track_names)} tracks"
        if not self.track_names_authoritative:
            tracks += " (unlabelled)"
        space = f"{self.stored_space or 'unknown'} -> {self.effective_space or 'unknown'}"
        bin_size = "unknown" if self.geometry.bin_size is None else str(self.geometry.bin_size)
        return (
            f"{self.species}: array={self.target_array!r}, {tracks}, space {space}, "
            f"L={self.geometry.input_length}, bins={self.geometry.stored_target_bins}, "
            f"bin_size={bin_size}, inverse={self.inverse_fidelity}"
        )


#: Hyperparameter key under which a checkpoint records its trained target views.
TRAINED_TARGET_VIEWS_KEY = "trained_target_views"


def target_views_to_records(views: Mapping[str, TargetView]) -> dict[str, dict[str, object]]:
    """Serialize resolved views as plain JSON-compatible primitives.

    The result contains only ``dict``/``list``/``str``/``int``/``bool``/``None``, so it
    survives ``torch.load(..., weights_only=True)`` when stored in Lightning
    hyperparameters. Dataset paths are deliberately not part of a view and are therefore
    never written into a checkpoint.

    Args:
        views: Resolved views keyed by species.

    Returns:
        ``{species: view record}``.
    """
    return {str(species): view.to_dict() for species, view in views.items()}


def target_views_from_records(value: object) -> dict[str, TargetView] | None:
    """Rebuild views from :func:`target_views_to_records` output, tolerantly.

    Legacy checkpoints record nothing, and a future schema may record something this
    version cannot interpret. Both are *unknown provenance*, not errors: the caller then
    proceeds with warnings (see
    :func:`~regrex.data.compatibility.check_compatibility`).

    Args:
        value: Raw value read from checkpoint hyperparameters, of any type.

    Returns:
        ``{species: TargetView}``, or ``None`` when nothing interpretable is recorded.
    """
    if not isinstance(value, Mapping) or not value:
        return None
    views: dict[str, TargetView] = {}
    for species, record in value.items():
        if not isinstance(record, Mapping):
            logger.warning("Checkpoint target view for %r is not a record; treating trained views as unknown.", species)
            return None
        try:
            views[str(species)] = TargetView.from_dict(record)
        except (KeyError, TypeError, ValueError) as error:
            logger.warning(
                "Could not read the checkpoint target view for %r (%s); treating trained views as unknown.",
                species,
                error,
            )
            return None
    return views


def pipeline_inverse_fidelity(pipeline: TargetPipeline | None) -> str:
    """Weakest inverse fidelity across a pipeline's stages.

    Args:
        pipeline: Runtime pipeline, or ``None`` for the no-op path.

    Returns:
        :data:`IDENTITY_FIDELITY` when no pipeline runs, otherwise the weakest stage
        ``inverse_kind`` (``"exact"`` < ``"approximate"`` < ``"lossy"`` < ``"unavailable"``).
    """
    if pipeline is None:
        return IDENTITY_FIDELITY
    return max(
        (record.inverse_kind for record in pipeline.records),
        key=_FIDELITY_ORDER.index,
    )


def _stored_bin_size(dataset: SingleSpecieDataset) -> int | None:
    """Bin size recorded on the selected target array, or ``None`` when unrecorded."""
    raw = dataset.targets.attrs.get("bin_size")
    if raw is None:
        return None
    try:
        bin_size = int(cast("int", raw))
    except (TypeError, ValueError):
        logger.warning(
            "[%s] target array %r records a non-integer bin_size %r; treating it as unknown.",
            dataset.species,
            dataset.target_array,
            raw,
        )
        return None
    if bin_size < 1:
        logger.warning(
            "[%s] target array %r records bin_size=%d; treating it as unknown.",
            dataset.species,
            dataset.target_array,
            bin_size,
        )
        return None
    return bin_size


def _track_names(dataset: SingleSpecieDataset) -> tuple[tuple[str, ...], bool]:
    """Ordered track names and whether the store actually supplied them.

    ``SingleSpecieDataset`` falls back to ``celltype_i`` placeholders when neither the
    species group nor the selected target array records ``celltype_names``. Authority is
    taken from that provenance flag, never from the text: a store may legitimately record
    ``"celltype_0", "celltype_1", ...`` as real names, and those must stay authoritative.
    """
    names = tuple(str(name) for name in cast("Sequence[object]", dataset.celltype_names))
    return names, bool(dataset.celltype_names_from_metadata)


def effective_processing_fingerprint(
    pipeline: TargetPipeline | None,
    record: TargetMaterializationRecord | None,
) -> str | None:
    """Fingerprint of the processing recipe behind the values a run actually sees.

    The same recipe can be applied at two different times: lazily at runtime, or once when
    a derived array was published. Comparing only the runtime pipeline would make a lazily
    processed run look incomparable to the materialized array carrying the *same* recipe,
    which is exactly the equivalence compatibility must recognise.

    Args:
        pipeline: Runtime pipeline applied to the stored targets, or ``None``.
        record: Publication record of the selected array, or ``None`` for the source array.

    Returns:
        The recipe fingerprint, the composition ``"<published>+<runtime>"`` when a runtime
        pipeline runs on top of a materialized array, or ``None`` when no processing is
        recorded on either side (i.e. raw stored values, or unknown provenance).
    """
    published = None if record is None else record.pipeline_fingerprint
    runtime = None if pipeline is None else pipeline.fingerprint
    if published is not None and runtime is not None:
        return f"{published}+{runtime}"
    return published if runtime is None else runtime


def resolve_target_view(
    dataset: SingleSpecieDataset,
    pipeline: TargetPipeline | None = None,
) -> TargetView:
    """Resolve the view for one species from its dataset and runtime pipeline.

    This is the single resolution path: :func:`resolve_target_views` calls it per species.
    Storage self-consistency (selected-array publication, track order, shape/dtype) was
    already enforced by :func:`~regrex.data.target_storage.resolve_target_array` when the
    dataset opened the array; the stored space and the pipeline/stored space relationship
    are read back through the existing storage validators rather than re-derived here.

    Args:
        dataset: Dataset that already resolved the selected target array.
        pipeline: Runtime target pipeline applied to this species, or ``None``.

    Returns:
        The resolved view for ``dataset.species``.

    Raises:
        ValueError: If the runtime pipeline cannot consume the stored targets.
    """
    group = cast("zarr.Group", dataset.specie_group)
    stored_space = stored_target_output_space(group, dataset.target_array)
    if pipeline is not None:
        validate_runtime_pipeline_space(
            pipeline,
            stored_space,
            context=f"species {dataset.species!r} target array {dataset.target_array!r}",
        )
    record = get_materialization_registry(group).get(dataset.target_array)
    track_names, authoritative = _track_names(dataset)
    targets_shape = tuple(int(dim) for dim in dataset.targets.shape)
    geometry = TargetGeometry(
        input_length=int(dataset.input_length),
        stored_target_bins=targets_shape[1],
        num_tracks=targets_shape[2],
        bin_size=_stored_bin_size(dataset),
        shift_pad=int(dataset.shift_pad),
    )
    return TargetView(
        species=str(dataset.species),
        target_array=str(dataset.target_array),
        track_names=track_names,
        geometry=geometry,
        track_names_authoritative=authoritative,
        stored_space=stored_space,
        effective_space=pipeline.output_space if pipeline is not None else stored_space,
        pipeline_fingerprint=None if pipeline is None else pipeline.fingerprint,
        processing_fingerprint=effective_processing_fingerprint(pipeline, record),
        materialization_fingerprint=None if record is None else record.materialization_fingerprint,
        inverse_fidelity=pipeline_inverse_fidelity(pipeline),
    )


def resolve_target_views(datamodule: object) -> dict[str, TargetView] | None:
    """Resolve one :class:`TargetView` per species from a datamodule.

    Args:
        datamodule: Datamodule with ``setup()`` already called. Only Zarr datamodules
            expose the per-species datasets a view needs.

    Returns:
        ``{species: TargetView}``, or ``None`` when the datamodule is not Zarr-backed
        (or has no datasets built): such runs carry no target contract to resolve and
        callers must fall back to warnings rather than fabricating one.
    """
    species_datasets = getattr(datamodule, "species_datasets", None)
    if not callable(species_datasets):
        logger.info(
            "Datamodule %s exposes no per-species Zarr datasets; no target view is resolved.",
            type(datamodule).__name__,
        )
        return None
    datasets = cast("dict[str, SingleSpecieDataset]", species_datasets())
    if not datasets:
        return None
    pipelines = cast("Mapping[str, TargetPipeline]", getattr(datamodule, "target_pipelines", {}) or {})
    return {species: resolve_target_view(dataset, pipelines.get(species)) for species, dataset in datasets.items()}
