"""Immutable data views over stored RegRex datasets.

``Data(path)`` opens a store from metadata only and exposes species selection and per-species
annotation metadata. Value access, in-memory data, persistence and the ``config`` route are not
implemented yet and raise ``NotImplementedError``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, TypedDict

from regrex.data.annotations import AxisName, InvalidAnnotationError, MissingAnnotationError
from regrex.data.dataset import RegRexDataset, SpeciesInfo, open_dataset
from regrex.data.dataset_store import resolve
from regrex.utils.logger import setup_logger

from ._contracts import _OMITTED, _Omitted, _unsupported

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    import pandas as pd
    import torch
    import xarray as xr

type _Array = npt.NDArray[np.generic] | torch.Tensor
type _Selection = str | Sequence[str] | pd.Series

logger = setup_logger(__name__)


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def _require_tracks(info: SpeciesInfo, store_path: str) -> None:
    """Require a registered tracks annotation covering the target's C tracks, from metadata only."""
    if info.n_tracks is None:
        _fail(
            MissingAnnotationError,
            f"[{info.name}] Data requires a registered tracks annotation with explicit track_id values, "
            f"but {store_path} has none; publish one with "
            "regrex.data.annotation_access.publish_frame(..., axis='tracks', ...) or rebuild the dataset.",
        )
    if info.n_tracks != info.n_celltypes:
        _fail(
            InvalidAnnotationError,
            f"[{info.name}] tracks annotation registers {info.n_tracks} tracks but 'target' has "
            f"{info.n_celltypes}; republish the tracks annotation for this store.",
        )


class _RequiredTargetMetadata(TypedDict):
    kind: Literal["counts", "continuous", "binary", "categorical"]


class TargetMetadata(_RequiredTargetMetadata, total=False):
    """Required scientific kind and optional categorical class order for a target array."""

    class_order: Sequence[str]


class Data:
    """Describe a dataset without loading sequence or target values.

    Target behavior: ``path`` and ``config`` are alternatives. Named configs are
    discovered in Hydra's ``data/`` group, including external search paths.
    ``config_dirs`` captures search directories using ``set_config_dirs``
    semantics; later global changes do not affect this declaration.
    Opening reads metadata only; selections and loading return new views.

    Implemented: ``Data(path)``, ``species``, ``select(species=...)`` and the per-species
    ``tracks``, ``sequences``, ``split_options`` and ``input_length``. Every species in a
    store must register a tracks annotation. Per-species access on a multi-species view
    requires ``select(species=...)``. The first ``sequences`` access applies the full
    annotation verification contract, which reads stored ``seq`` values in row chunks to
    check sequence hashes. All other construction, access and operations raise
    ``NotImplementedError``.
    """

    __slots__ = ("_annotations", "_dataset", "_species_infos")

    _dataset: RegRexDataset
    _species_infos: tuple[SpeciesInfo, ...]
    _annotations: dict[AxisName, pd.DataFrame]

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        config: str | None = None,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
        **config_params: object,
    ) -> None:
        """Declare a store path or named data config with explicit config parameters.

        Raises:
            ValueError: Both or neither of ``path`` and ``config`` are given.
            NotImplementedError: ``config`` is given, or ``path`` is combined with
                ``config_dirs`` or config parameters.
            FileNotFoundError: No Zarr store exists at ``path``.
            MissingAnnotationError: A species has no registered tracks annotation.
            InvalidAnnotationError: A tracks annotation does not match the target's tracks.
        """
        if path is not None and config is not None:
            _fail(ValueError, "Data takes either a store path or config=, not both.")
        if config is not None:
            _unsupported("Data(config=...)")
        if path is None:
            _fail(ValueError, "Data needs a dataset store path, for example Data('dataset.zarr').")
        if config_dirs is not _OMITTED or config_params:
            _unsupported("Data(path) with config_dirs or config parameters")
        dataset = open_dataset(path)
        for info in dataset.species:
            _require_tracks(info, dataset.store_path)
        self._bind(dataset, dataset.species)

    def _bind(self, dataset: RegRexDataset, species: tuple[SpeciesInfo, ...]) -> None:
        self._dataset = dataset
        self._species_infos = species
        self._annotations = {}

    def _view(self, species: tuple[SpeciesInfo, ...]) -> Data:
        view = object.__new__(type(self))
        view._bind(self._dataset, species)
        return view

    def _single_species(self, accessor: str) -> SpeciesInfo:
        if len(self._species_infos) == 1:
            return self._species_infos[0]
        names = self.species
        return _fail(
            ValueError,
            f"Data.{accessor} is per-species, but this view has species {list(names)}; "
            f"select one first, for example data.select(species={names[0]!r}).{accessor}.",
        )

    def _annotation(self, axis: AxisName) -> pd.DataFrame:
        info = self._single_species(axis)
        frame = self._annotations.get(axis)
        if frame is None:
            frame = resolve(self._dataset.store_path, info.name, axis).read()
            self._annotations[axis] = frame
        return frame.copy()

    @classmethod
    def from_arrays(
        cls,
        seq: _Array,
        targets: _Array | Mapping[str, _Array],
        *,
        tracks: pd.DataFrame,
        sequences: pd.DataFrame,
        species: str,
        target_metadata: Mapping[str, TargetMetadata],
        duplicate_sequence_policy: Literal["auto", "allow", "reject"] = "auto",
    ) -> Data:
        """Declare one species group of in-memory data from explicitly supplied metadata.

        Args:
            seq: Canonically encoded integer DNA, shape ``(N, L)``.
            targets: Numeric targets, shape ``(N, output_bins, C)``, or named
                arrays of that shape. Target kind must be declared, not inferred.
            tracks: Track annotations with explicit ``track_id`` values for the C tracks.
            sequences: Annotations for N rows with unique row IDs, split/fold
                columns or real chromosome/start/end coordinates.
            species: Species label for this group of arrays and annotations.
            target_metadata: Metadata keyed by target array name. An unnamed target
                array uses ``"target"``; categorical targets require ``class_order``.
            duplicate_sequence_policy: DNA duplicate policy. ``"auto"`` permits
                equal DNA only when every duplicate row has a complete real and
                distinct chromosome/start/end coordinate tuple, since short
                sequences at distinct genomic loci can match; it rejects
                coordinate-free and same-locus duplicates. ``"allow"`` and
                ``"reject"`` explicitly override that policy.

        Scientific metadata validation and storage remain unsupported in this
        contract-only scaffold. A future persisted store records and verifies the
        selected duplicate policy. Values are never used to infer kind, class
        order or species.
        """
        _unsupported("Data.from_arrays")

    def select(
        self,
        *,
        species: str | None = None,
        tracks: _Selection | None = None,
        sequences: _Selection | None = None,
    ) -> Data:
        """Return a new selection by IDs or boolean annotation Series, never mutate self.

        Only species selection is implemented; track and sequence selection raise
        ``NotImplementedError``.

        Raises:
            KeyError: ``species`` is not in this view.
        """
        if tracks is not None or sequences is not None:
            _unsupported("Data.select(tracks=..., sequences=...)")
        if species is None:
            return self._view(self._species_infos)
        selected = tuple(info for info in self._species_infos if info.name == species)
        if not selected:
            _fail(KeyError, f"Species {species!r} is not in this Data view; available species: {list(self.species)}.")
        return self._view(selected)

    def load(self) -> Data:
        """Return a new in-memory Data containing only the current selection."""
        _unsupported("Data.load")

    def to_zarr(self, path: str | Path) -> Data:
        """Persist the selection and return a new exportable Data, leaving self unchanged."""
        _unsupported("Data.to_zarr")

    def seq(self, ids: Sequence[str] | None = None, as_str: bool = False) -> _Array | list[str]:
        """Read integer DNA ``(B, L)`` for selected IDs, or decoded strings when requested."""
        _unsupported("Data.seq")

    def target(
        self,
        tracks: _Selection | None = None,
        sequences: _Selection | None = None,
        array: str = "target",
    ) -> _Array:
        """Read the named target values as ``(B, output_bins, C)``."""
        _unsupported("Data.target")

    def to_xarray(self) -> xr.Dataset:
        """Return a lazy signal dataset with sequence, bin and track dimensions."""
        _unsupported("Data.to_xarray")

    def preview(self) -> Mapping[str, object]:
        """Describe metadata, geometry, target capabilities and exportability without reading values."""
        _unsupported("Data.preview")

    def describe(self, *, num_workers: int = 0) -> pd.DataFrame:
        """Read all selected values in chunks for per-track statistics; default to no worker processes."""
        _unsupported("Data.describe")

    @property
    def config(self) -> Mapping[str, object]:
        """Return the data configuration, including recorded selections."""
        _unsupported("Data.config")

    @property
    def species(self) -> tuple[str, ...]:
        """Return the available species, never cell types."""
        return tuple(info.name for info in self._species_infos)

    @property
    def tracks(self) -> pd.DataFrame:
        """Return track annotations; multi-species views require explicit species selection.

        The table is verified against the store and returned as a copy owned by the caller.
        """
        return self._annotation("tracks")

    @property
    def sequences(self) -> pd.DataFrame:
        """Return sequence annotations; multi-species views require explicit species selection.

        The first access verifies the annotation against the store, including hashes of the stored
        ``seq`` rows read in chunks. The table is returned as a copy owned by the caller.
        """
        return self._annotation("sequences")

    @property
    def targets(self) -> Mapping[str, Mapping[str, object]]:
        """Describe each target array for the selected species.

        Entries declare ``kind`` (counts, continuous, binary or categorical),
        derived ``output_bins`` and ``num_tracks`` (C), recorded ``processing``,
        and, for categorical targets, ``class_order``. No normalization strategy
        or scientific kind is inferred.
        """
        _unsupported("Data.targets")

    @property
    def split_options(self) -> tuple[str, ...]:
        """Return stored split choices; loading never generates splits."""
        return self._single_species("split_options").split_options

    @property
    def input_length(self) -> int:
        """Return the selected species' sequence length L."""
        return self._single_species("input_length").input_length

    @property
    def stranded(self) -> bool:
        """Report whether the selected data is stranded."""
        _unsupported("Data.stranded")

    @property
    def has_target_mask(self) -> bool:
        """Report target-mask presence, without implementing masking."""
        _unsupported("Data.has_target_mask")
