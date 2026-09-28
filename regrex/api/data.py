"""Immutable data views over stored RegRex datasets.

``Data(path)`` opens a store from metadata only and exposes species, track and sequence
selection, per-species annotation metadata, and selected DNA and target values.
``Data.from_arrays`` writes caller arrays to a store held in memory and reads it the same way.
Persistence and the ``config`` route are not implemented yet and raise ``NotImplementedError``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from heapq import nsmallest
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, cast

import numpy as np
import pandas as pd
import zarr

from regrex.data.annotation_access import publish_frame
from regrex.data.annotations import (
    SEQUENCES,
    TRACKS,
    AxisName,
    InvalidAnnotationError,
    MissingAnnotationError,
    from_frame,
    get_axis,
)
from regrex.data.dataset import RegRexDataset, SpeciesInfo, open_dataset
from regrex.data.dataset_store import (
    annotation_label,
    open_store,
    read_seq,
    read_target,
    resolve,
    species_group,
    write_species_arrays,
)
from regrex.data.memory_store import MemoryStore
from regrex.data.target_storage import TargetMetadata, publish_target_metadata, read_target_metadata
from regrex.utils.logger import setup_logger
from regrex.utils.memory import require_memory
from regrex.utils.sequence_encoding import indices_to_seq

from ._contracts import _OMITTED, _Omitted, _unsupported

if TYPE_CHECKING:
    import numpy.typing as npt
    import torch
    import xarray as xr

type _Array = npt.NDArray[np.generic] | torch.Tensor
type _Selection = str | Sequence[str] | pd.Series
type _Positions = Sequence[int] | npt.NDArray[np.integer]

logger = setup_logger(__name__)


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def _require_tracks(info: SpeciesInfo, store_path: str) -> None:
    """Require a registered tracks annotation covering the target's C tracks, from metadata only."""
    if info.n_tracks_anno is None:
        _fail(
            MissingAnnotationError,
            f"[{info.name}] Data requires a registered tracks annotation with explicit track_id values, "
            f"but {store_path} has none; publish one with "
            "regrex.data.annotation_access.publish_frame(..., axis='tracks', ...) or rebuild the dataset.",
        )
    if info.n_tracks_anno != info.n_tracks_data:
        _fail(
            InvalidAnnotationError,
            f"[{info.name}] tracks annotation registers {info.n_tracks_anno} tracks but 'target' has "
            f"{info.n_tracks_data}; republish the tracks annotation for this store.",
        )


_ID_NAMES: dict[AxisName, str] = {"tracks": TRACKS.id_name, "sequences": SEQUENCES.id_name}


def _selected_labels(frame: pd.DataFrame, selector: _Selection, *, axis: AxisName, label: str) -> pd.Index:
    """Resolve IDs or a boolean Series to row labels of the current annotation ``frame``.

    IDs keep the requested order and must be unique and present in ``frame``. A boolean Series
    aligns by row label to exactly the labels of ``frame`` and keeps the frame's order.
    """
    id_name = _ID_NAMES[axis]
    if isinstance(selector, pd.Series):
        if not pd.api.types.is_bool_dtype(selector.dtype):
            _fail(
                TypeError,
                f"{label}: a Series selecting {axis} must be boolean; got dtype {selector.dtype}. "
                f"Build it from data.{axis}, for example data.{axis}[column] == value.",
            )
        if selector.isna().any():
            _fail(ValueError, f"{label}: the boolean Series selecting {axis} contains missing values.")
        if selector.index.has_duplicates:
            _fail(ValueError, f"{label}: the boolean Series selecting {axis} has duplicate row labels.")
        missing = frame.index.difference(selector.index, sort=False)
        extra = selector.index.difference(frame.index, sort=False)
        if len(missing) or len(extra):
            _fail(
                ValueError,
                f"{label}: the boolean Series must have exactly the row labels of data.{axis} "
                f"({len(missing)} missing, e.g. {list(missing[:3])}; {len(extra)} extra, e.g. {list(extra[:3])}). "
                f"Series align by row label, not by position or {id_name}.",
            )
        return frame.index[selector.reindex(frame.index).to_numpy(dtype=bool)]

    requested = [selector] if isinstance(selector, str) else list(selector)
    non_ids = [value for value in requested if not isinstance(value, str)]
    if non_ids:
        _fail(
            TypeError,
            f"{label}: {axis} are selected by {id_name} strings or a boolean Series from data.{axis}; "
            f"got {type(non_ids[0]).__name__} {non_ids[0]!r}. Row numbers are not IDs.",
        )
    requested_index = pd.Index(requested, dtype=object)
    duplicates = requested_index[requested_index.duplicated()].unique().tolist()
    if duplicates:
        _fail(ValueError, f"{label}: each {id_name} may be requested once; duplicated: {duplicates[:5]}.")
    positions = pd.Index(frame[id_name], dtype=object).get_indexer(requested_index)
    unknown = [value for value, position in zip(requested, positions, strict=True) if position < 0]
    if unknown:
        _fail(
            KeyError,
            f"{label}: {len(unknown)} {id_name} value(s) are not in this Data view ({len(frame)} {axis}), "
            f"e.g. {unknown[:5]}.",
        )
    return frame.index[positions]


def _positional_labels(frame: pd.DataFrame, positions: _Positions, *, axis: AxisName, label: str) -> pd.Index:
    """Resolve zero-based positions within the current annotation ``frame`` to its row labels.

    Positions keep the requested order and must be unique, non-negative integers below the
    current row count. They count rows of this view, never stored row labels or IDs.
    """
    if isinstance(positions, pd.Series | str | bytes) or not isinstance(positions, Sequence | np.ndarray):
        _fail(
            TypeError,
            f"{label}: {axis} are selected by a sequence of zero-based positions within this view; got "
            f"{type(positions).__name__}. Use data.select({axis}=...) for IDs or a boolean Series.",
        )
    requested = list(positions)
    non_integers = [value for value in requested if isinstance(value, bool) or not isinstance(value, int | np.integer)]
    if non_integers:
        _fail(
            TypeError,
            f"{label}: {axis} positions must be integers; got {type(non_integers[0]).__name__} {non_integers[0]!r}. "
            f"Use data.select({axis}=...) for IDs.",
        )
    as_ints = [int(value) for value in requested]
    out_of_range = [value for value in as_ints if not 0 <= value < len(frame)]
    if out_of_range:
        _fail(
            IndexError,
            f"{label}: {axis} positions are zero-based within this view of {len(frame)} {axis}; "
            f"out of range: {out_of_range[:5]}.",
        )
    duplicates = nsmallest(5, (value for value, count in Counter(as_ints).items() if count > 1))
    if duplicates:
        _fail(ValueError, f"{label}: each {axis} position may be requested once; duplicated: {duplicates}.")
    return frame.index[as_ints]


_PRODUCED_BY = "regrex.api.Data.from_arrays"


def _as_numpy(value: object, name: str, *, label: str) -> npt.NDArray[np.generic]:
    """A NumPy view of a NumPy array or tensor; the store write makes the owned copy."""
    if isinstance(value, np.ndarray):
        return value
    if type(value).__module__.startswith("torch") and hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return _fail(TypeError, f"{label}: {name} must be a NumPy array or torch.Tensor; got {type(value).__name__}.")


def _supplied_descriptions(frame: pd.DataFrame, id_name: str, coordinates: Sequence[str]) -> dict[str, str]:
    """Provenance-only descriptions for caller columns; coordinates get canonical ones."""
    skipped = {id_name, *coordinates}
    return {
        str(name): f"Column {name!r} supplied to Data.from_arrays." for name in frame.columns if name not in skipped
    }


class Data:
    """Describe a dataset without loading sequence or target values.

    Target behavior: ``path`` and ``config`` are alternatives. Named configs are
    discovered in Hydra's ``data/`` group, including external search paths.
    ``config_dirs`` captures search directories using ``set_config_dirs``
    semantics; later global changes do not affect this declaration.
    Opening reads metadata only; selections and loading return new views.

    Implemented: ``Data(path)``, ``Data.from_arrays``, ``species``, ``select``, ``seq``,
    ``target`` and the per-species ``tracks``, ``sequences``, ``target_metadata``,
    ``split_options`` and ``input_length``. Every
    species in a store must register a tracks annotation. Per-species access on a
    multi-species view requires ``select(species=...)``. The first ``sequences`` access or
    sequence selection applies the full annotation verification contract, which reads
    stored ``seq`` values in row chunks to check sequence hashes; views derived for the same
    species reuse tables their source already verified. Value reads touch only
    the selected rows and tracks. All other construction, access and operations raise
    ``NotImplementedError``.

    ``Data.from_arrays`` builds the same stored layout in this process's memory; that Data
    cannot be pickled or sent to another process.
    """

    __slots__ = ("_annotations", "_dataset", "_owner", "_positions", "_species_infos")

    _dataset: RegRexDataset
    _species_infos: tuple[SpeciesInfo, ...]
    # Stored row positions of each selected axis, read-only; an absent axis is unselected.
    _positions: dict[AxisName, npt.NDArray[np.intp]]
    # Verified, unselected annotation frames; never mutated or returned directly.
    _annotations: dict[AxisName, pd.DataFrame]
    # Keeps an in-memory store alive while any view reads it; None for stores on disk.
    _owner: MemoryStore | None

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
        self._bind(dataset, dataset.species, {}, {}, owner=None)

    def _bind(
        self,
        dataset: RegRexDataset,
        species: tuple[SpeciesInfo, ...],
        positions: Mapping[AxisName, npt.NDArray[np.intp]],
        annotations: Mapping[AxisName, pd.DataFrame],
        *,
        owner: MemoryStore | None,
    ) -> None:
        self._dataset = dataset
        self._species_infos = species
        self._positions = dict(positions)
        self._annotations = dict(annotations)
        self._owner = owner

    def _view(self, species: tuple[SpeciesInfo, ...], positions: Mapping[AxisName, npt.NDArray[np.intp]]) -> Data:
        """Return a new view; verified annotations carry over only for the same species."""
        view = object.__new__(type(self))
        annotations = self._annotations if species == self._species_infos else {}
        view._bind(self._dataset, species, positions, annotations, owner=self._owner)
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

    def _frame(self, axis: AxisName, accessor: str) -> pd.DataFrame:
        """Return the selected annotation rows, labelled by stored position; callers must not mutate it."""
        info = self._single_species(accessor)
        frame = self._annotations.get(axis)
        if frame is None:
            frame = resolve(self._dataset.store_path, info.name, axis).read()
            if not frame.index.equals(pd.RangeIndex(len(frame))):
                _fail(
                    InvalidAnnotationError,
                    f"[{info.name}] {axis} annotation rows must be labelled by stored position; got {frame.index!r}.",
                )
            self._annotations[axis] = frame
        positions = self._positions.get(axis)
        return frame if positions is None else frame.take(positions)

    def _annotation(self, axis: AxisName) -> pd.DataFrame:
        return self._frame(axis, axis).copy()

    def _select_axes(
        self,
        tracks: _Selection | _Positions | None,
        sequences: _Selection | _Positions | None,
        accessor: str,
        *,
        resolve: Callable[..., pd.Index] = _selected_labels,
    ) -> Data:
        """Narrow this single-species view by track and sequence selectors, relative to its rows."""
        if tracks is None and sequences is None:
            return self
        positions = dict(self._positions)
        selectors: tuple[tuple[AxisName, _Selection | _Positions | None], ...] = (
            ("tracks", tracks),
            ("sequences", sequences),
        )
        for axis, selector in selectors:
            if selector is None:
                continue
            frame = self._frame(axis, accessor)
            label = f"[{self._species_infos[0].name}] Data.{accessor}"
            selected = np.array(resolve(frame, selector, axis=axis, label=label), dtype=np.intp)
            selected.flags.writeable = False
            positions[axis] = selected
        return self._view(self._species_infos, positions)

    def _rows(self, axis: AxisName) -> npt.NDArray[np.intp] | slice:
        return self._positions.get(axis, slice(None))

    def _species_group(self) -> zarr.Group:
        return species_group(open_store(self._dataset.store_path), self._species_infos[0].name)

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

        The arrays and tables are written to a new store in this process's memory under the
        same rules as a stored dataset, so later changes to the caller's inputs do not affect
        the result. DNA is stored as ``int8`` and read back as ``int64``; targets keep their
        dtype. Annotation rows keep their order and are relabelled by position; the
        ``DataFrame`` index is ignored, and IDs come only from the ``track_id`` and ``id``
        columns. Other columns must be int, float, bool or str; they are kept without a declared
        role, so ``split_options`` only offers ``chromosome`` when coordinates are given. No
        split is generated and targets are not normalized. Values are never used to infer kind,
        class order or species. The result cannot be pickled or sent to another process.

        Raises:
            TypeError: An input has the wrong type or dtype, for example one-hot or float DNA.
            ValueError: A shape, encoding, target name, species or metadata entry is invalid, or
                rows or tracks are misaligned. A ``target`` array is required.
            InvalidAnnotationError: IDs are missing, repeated or not strings, a column has an
                unsupported type, coordinates are partial or invalid, or duplicate DNA violates
                ``duplicate_sequence_policy``.
            MemoryError: The inputs would not fit in available memory; nothing is written.
        """
        if not isinstance(species, str) or not species.strip():
            _fail(ValueError, f"Data.from_arrays needs a non-empty species label; got {species!r}.")
        label = f"[{species}] Data.from_arrays"
        tables: dict[AxisName, pd.DataFrame] = {"tracks": tracks, "sequences": sequences}
        for axis, frame in tables.items():
            if not isinstance(frame, pd.DataFrame):
                _fail(TypeError, f"{label}: {axis} must be a pandas DataFrame; got {type(frame).__name__}.")
        # Validate the tables under the stored rules before any write; publication repeats this.
        described: dict[AxisName, dict[str, str]] = {}
        for axis, frame in tables.items():
            schema = get_axis(axis)
            described[axis] = _supplied_descriptions(frame, schema.id_name, list(schema.coordinates))
            from_frame(
                frame,
                schema,
                label=annotation_label(species, axis),
                description=f"{axis.capitalize()} supplied to Data.from_arrays.",
                variables=described[axis],
            )
        dna = _as_numpy(seq, "seq", label=label)
        supplied = targets.items() if isinstance(targets, Mapping) else (("target", targets),)
        arrays = {name: _as_numpy(value, f"target {name!r}", label=label) for name, value in supplied}
        if not isinstance(target_metadata, Mapping):
            _fail(TypeError, f"{label}: target_metadata must map each target array name to its metadata.")
        missing = [name for name in arrays if name not in target_metadata]
        unexpected = [name for name in target_metadata if name not in arrays]
        if missing or unexpected:
            _fail(
                ValueError,
                f"{label}: target_metadata must describe exactly the target arrays {list(arrays)}; "
                f"missing {missing}, unexpected {unexpected}.",
            )
        require_memory(
            dna.nbytes + sum(array.nbytes for array in arrays.values()),
            what=f"{label} storing {len(dna)} sequences and {len(arrays)} target array(s)",
            remedy="pass fewer rows, or build a stored dataset on disk and open it with Data(path)",
        )

        store = MemoryStore()
        try:
            write_species_arrays(store.url, species, seq=dna, targets=arrays, ids=list(sequences[SEQUENCES.id_name]))
            for axis, frame in tables.items():
                publish_frame(
                    store.url,
                    species,
                    axis,
                    frame,
                    description=f"{axis.capitalize()} supplied to Data.from_arrays.",
                    variables=described[axis],
                    produced_by=_PRODUCED_BY,
                    duplicate_sequence_policy=duplicate_sequence_policy if axis == "sequences" else None,
                )
            publish_target_metadata(store.url, species, target_metadata)
        except Exception:
            logger.error(f"{label}: the inputs were rejected while building the in-memory store {store.url}.")
            store.close()
            raise
        data = cls(store.url)
        data._owner = store
        return data

    def select(
        self,
        *,
        species: str | None = None,
        tracks: _Selection | None = None,
        sequences: _Selection | None = None,
    ) -> Data:
        """Return a new selection by IDs or boolean annotation Series, never mutate self.

        ``species`` applies first. Track and sequence selection are per-species and narrow the
        current view. IDs (``track_id`` or sequence ``id``) keep the requested order. A boolean
        Series must have exactly the row labels of ``data.tracks``/``data.sequences`` (in any
        order) and keeps the view's order; selected tables keep those row labels. Sequence
        selection applies the full sequence annotation verification on first use.

        Raises:
            KeyError: ``species`` or a requested ID is not in this view.
            ValueError: The view has several species, an ID is repeated, or a Series has
                missing values or row labels that differ from the current annotation.
            TypeError: A Series is not boolean or an ID is not a string.
        """
        view = self
        if species is not None:
            selected = tuple(info for info in self._species_infos if info.name == species)
            if not selected:
                _fail(
                    KeyError, f"Species {species!r} is not in this Data view; available species: {list(self.species)}."
                )
            # Track/sequence positions exist only on single-species views, so they carry over unchanged.
            view = self._view(selected, self._positions)
        if tracks is not None or sequences is not None:
            view._single_species("select(tracks=..., sequences=...)")
        narrowed = view._select_axes(tracks, sequences, "select")
        return narrowed if narrowed is not self else self._view(self._species_infos, self._positions)

    def isel(self, *, tracks: _Positions | None = None, sequences: _Positions | None = None) -> Data:
        """Return a new selection by zero-based positions within this view, never mutate self.

        Positions count the rows of the current ``tracks``/``sequences`` tables, so ``0`` is the
        first row shown, whatever its row label or ID; they keep the requested order. Use
        ``select`` for IDs or boolean Series. Sequence selection applies the full sequence
        annotation verification on first use.

        Raises:
            ValueError: The view has several species, or a position is repeated.
            IndexError: A position is negative or not below the current row count.
            TypeError: The positions are not a sequence of integers.
        """
        self._single_species("isel(tracks=..., sequences=...)")
        narrowed = self._select_axes(tracks, sequences, "isel", resolve=_positional_labels)
        return narrowed if narrowed is not self else self._view(self._species_infos, self._positions)

    def load(self) -> Data:
        """Return a new in-memory Data containing only the current selection."""
        _unsupported("Data.load")

    def to_zarr(self, path: str | Path) -> Data:
        """Persist the selection and return a new exportable Data, leaving self unchanged."""
        _unsupported("Data.to_zarr")

    def seq(self, ids: Sequence[str] | None = None, as_str: bool = False) -> _Array | list[str]:
        """Read integer DNA ``(B, L)`` for selected IDs, or decoded strings when requested.

        Args:
            ids: Sequence IDs within this view, in the order to return; all selected rows when
                ``None``.
            as_str: Return canonical strings (``N`` for N and ``.`` for padding) instead.

        Returns:
            A caller-owned ``int64`` NumPy array of shape ``(B, input_length)`` using the
            canonical encoding, with any stored ``shift_pad`` flanks removed. No random crop,
            shift, reverse complement or augmentation is applied.

        Raises:
            MemoryError: The estimated array allocation exceeds detected available memory.
        """
        info = self._single_species("seq")
        if isinstance(ids, pd.Series):
            _fail(
                TypeError,
                "Data.seq(ids=...) takes sequence IDs; select with a boolean Series via data.select(sequences=...).",
            )
        view = self if ids is None else self._select_axes(None, ids, "seq")
        indices = read_seq(view._species_group(), view._rows("sequences"), label=f"[{info.name}]")
        if as_str:
            return [indices_to_seq(row) for row in indices]
        return indices

    def target(
        self,
        tracks: _Selection | None = None,
        sequences: _Selection | None = None,
        array: str = "target",
    ) -> _Array:
        """Read the named target values as ``(B, output_bins, C)``.

        Args:
            tracks: Track IDs or boolean Series narrowing this view's tracks, as in ``select``.
            sequences: Sequence IDs or boolean Series narrowing this view's rows, as in ``select``.
            array: Stored target array name, ``"target"`` or a ``"target__*"`` name.

        Returns:
            A caller-owned NumPy array holding every selected row for every selected track, in
            selection order, with the stored dtype. ``output_bins`` is the array's own bin count.

        Raises:
            KeyError: ``array`` is not stored for this species, or a requested ID is unknown.
            ValueError: ``array`` does not have shape ``(N, output_bins, C)`` aligned with the
                sequences and tracks annotations; axes are never remapped or broadcast.
            MemoryError: The estimated array allocation exceeds detected available memory.
        """
        info = self._single_species("target")
        view = self._select_axes(tracks, sequences, "target")
        return read_target(
            view._species_group(), array, view._rows("sequences"), view._rows("tracks"), label=f"[{info.name}]"
        )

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
        """Return the selected track annotations; multi-species views require explicit species selection.

        The table is verified against the store and returned as a copy owned by the caller. Row
        labels are stored positions, so boolean Series built from it align with ``select``.
        """
        return self._annotation("tracks")

    @property
    def sequences(self) -> pd.DataFrame:
        """Return the selected sequence annotations; multi-species views require explicit species selection.

        The first access verifies the annotation against the store, including hashes of the stored
        ``seq`` rows read in chunks. The table is returned as a copy owned by the caller. Row labels
        are stored positions, so boolean Series built from it align with ``select``.
        """
        return self._annotation("sequences")

    @property
    def target_metadata(self) -> Mapping[str, Mapping[str, object]]:
        """Describe each target array for the selected species.

        Entries hold the declared ``kind`` (counts, continuous, binary or categorical) and, for
        categorical targets, ``class_order``, plus the array's ``output_bins`` and the selected
        ``num_tracks`` (C). No normalization strategy or scientific kind is inferred. Each call
        returns new mappings, read from metadata only.

        Raises:
            ValueError: A stored target array has no declared kind; the message names the
                arrays and the ``publish_target_metadata`` call that declares them.
        """
        info = self._single_species("target_metadata")
        group = self._species_group()
        label = f"[{info.name}]"
        declared = read_target_metadata(group, label=label)
        undeclared = [name for name in info.target_arrays if name not in declared]
        if undeclared:
            _fail(
                ValueError,
                f"{label} target arrays {undeclared} have no declared kind; declare them with "
                f"regrex.data.target_storage.publish_target_metadata(store, {info.name!r}, "
                "{name: {'kind': ...}}).",
            )
        num_tracks = len(self._frame("tracks", "target_metadata"))
        return {
            name: {
                "kind": declared[name]["kind"],
                "output_bins": int(cast(zarr.Array, group[name]).shape[1]),
                "num_tracks": num_tracks,
                **({"class_order": declared[name]["class_order"]} if "class_order" in declared[name] else {}),
            }
            for name in info.target_arrays
        }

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
