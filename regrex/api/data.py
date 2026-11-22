"""Immutable data views over stored RegRex datasets.

``Data(path)`` and ``Data(config=...)`` open a store from metadata only and expose species,
track and sequence selection, split choice, per-species annotation metadata, and selected DNA
and target values. ``Data.config`` records a view of a persistent store for replay.
``Data.from_arrays`` and ``Data.from_bigwigs`` can construct process-owned in-memory stores.
``Data.to_zarr`` persists a view; ``Data.compute_specificity`` scores selected regions and tracks.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, cast

import numpy as np
import pandas as pd
import zarr

from regrex._config.data import _compose_data_config
from regrex.data.storage.annotation_access import set_annotation_variables
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import (
    SEQUENCES,
    TARGET_INVALIDITY_VARIABLES,
    TRACKS,
    UNSTRANDED,
    AnnotationVariable,
    AxisName,
    InvalidAnnotationError,
)
from regrex.data.storage.data_view import (
    SplitChoice,
    annotation_split,
    check_positions,
    local_source,
    resolve_view,
    view_config,
)
from regrex.data.storage.dataset import RegRexDataset, SpeciesInfo, open_dataset
from regrex.data.storage.dataset_store import open_store, species_group
from regrex.data.storage.memory_store import MemoryStore, build_memory_store
from regrex.data.storage.sequence_inputs import read_sequence_inputs, validated_counts
from regrex.data.storage.store_arrays import read_seq, read_target
from regrex.data.storage.store_assembly import new_store_destination, publish_new_store, require_new_store_path
from regrex.data.storage.store_export import publication_from_store_view
from regrex.data.storage.target_storage import (  # TargetMetadata is re-exported as regrex.TargetMetadata.
    TargetMetadata,
    describe_targets,
    verify_materialization,
)
from regrex.data.targets.specificity import SpecificityMethod
from regrex.utils.logger import setup_logger
from regrex.utils.memory import require_memory
from regrex.utils.sequence_encoding import indices_to_seq

from ._config_context import _capture_config_context
from ._contracts import _OMITTED, _Omitted, _unsupported

if TYPE_CHECKING:
    import numpy.typing as npt
    import torch
    import xarray as xr
    from zarr.core.common import JSON

    from regrex.data.targets.target_geometry import TargetAlignment
    from regrex.data.targets.target_processing import TargetChunk

type _Array = npt.NDArray[np.generic] | torch.Tensor
type _Selection = str | Sequence[str] | pd.Series
type _Positions = Sequence[int] | npt.NDArray[np.integer]

logger = setup_logger(__name__)


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


_ID_NAMES: dict[AxisName, str] = {"tracks": TRACKS.id_name, "sequences": SEQUENCES.id_name}
_PEAK_NORMALIZATION_ATTR = "regrex_peak_normalization"


def _valid_target_rows(frame: pd.DataFrame, output_bins: int, *, label: str) -> npt.NDArray[np.bool_]:
    """Rows whose complete target window is valid, in annotation order."""
    present = set(TARGET_INVALIDITY_VARIABLES) & set(frame.columns)
    if not present:
        return np.ones(len(frame), dtype=bool)
    if len(present) != len(TARGET_INVALIDITY_VARIABLES):
        _fail(ValueError, f"{label} Both target-invalidity annotation columns are required.")
    left, right = (validated_counts(frame, name, output_bins, label=label) for name in TARGET_INVALIDITY_VARIABLES)
    if np.any(left > output_bins - right):
        _fail(ValueError, f"{label} Target-invalidity counts exceed the output bin count.")
    return (left == 0) & (right == 0)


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


def _as_numpy(value: object, name: str, *, label: str) -> npt.NDArray[np.generic]:
    """A NumPy view of a NumPy array or tensor; the store write makes the owned copy."""
    if isinstance(value, np.ndarray):
        return value
    if type(value).__module__.startswith("torch") and hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return _fail(TypeError, f"{label}: {name} must be a NumPy array or torch.Tensor; got {type(value).__name__}.")


class Data:
    """Describe a dataset without loading sequence or target values.

    ``path`` and ``config`` are alternatives. Named configs are discovered in Hydra's
    ``data/`` group, including external search paths. ``config_dirs`` captures search
    directories using ``set_config_dirs`` semantics; later global changes do not affect this
    declaration. Opening reads metadata only; selections and splits return new views.

    Implemented: ``Data(path)``, ``Data(config=...)``, ``Data.from_arrays``, ``Data.from_bigwigs``, ``species``,
    ``select``, ``isel``, ``split``, ``to_zarr``, ``config``, ``seq``, ``sequence_inputs``,
    ``target``, ``specificity``, ``preview`` and the
    per-species ``tracks``, ``sequences``,
    ``target_metadata``, ``split_options``, ``input_length``, ``stranded`` and
    ``has_target_mask``. Target kind and strand are declared, never inferred: undeclared
    stored metadata still opens and previews, but ``target_metadata`` and ``stranded`` raise
    with the call that declares it, while invalid declarations fail at open. Every
    species in a store must register a tracks annotation. Per-species access on a
    multi-species view requires ``select(species=...)``. The first ``sequences`` access or
    sequence ID/boolean selection applies the full annotation verification contract, which reads
    stored ``seq`` values in row chunks to check sequence hashes; views derived for the same
    species reuse tables their source already verified. Positional ``isel`` reads metadata
    only and defers annotation verification until annotation or ID/boolean access. Value reads touch only
    the selected rows and tracks. All other construction, access and operations raise
    ``NotImplementedError``.

    In-memory constructors build the same stored layout in this process's memory; that Data
    cannot be pickled or sent to another process.
    """

    __slots__ = ("_annotations", "_dataset", "_owner", "_positions", "_species_infos", "_split")

    _dataset: RegRexDataset
    _species_infos: tuple[SpeciesInfo, ...]
    # Stored row positions of each selected axis, read-only; an absent axis is unselected.
    _positions: dict[AxisName, npt.NDArray[np.intp]]
    # Verified, unselected annotation frames; never mutated or returned directly.
    _annotations: dict[tuple[str, AxisName], pd.DataFrame]
    # Keeps an in-memory store alive while any view reads it; None for stores on disk.
    _owner: MemoryStore | None
    # Chosen partition of a single-species view; rows keep their assignments. None: no split.
    _split: SplitChoice | None

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        config: str | None = None,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
        **config_params: object,
    ) -> None:
        """Declare a store path, or a named ``data`` config with explicit config parameters.

        ``Data(path)`` opens every species of the store. ``Data(config=name, **config_params)``
        composes ``data/<name>`` and takes ``zarr_root``, ``mode`` (``"single-species"`` or
        ``"multi-species"``), ``species`` (a name, or a list for multi-species), ``split_config``
        (``{"method": "annotation", "column": ...}``, ``{"method": "chromosome", ...}`` with
        explicit ``*_chroms`` lists, or ``None`` for no split) and ``selection`` as recorded by
        ``Data.config``. Parameters replace the config's values as Python values; omit one to keep
        the config's value. Local store paths resolve against the working directory now.

        Raises:
            ValueError: Both or neither of ``path`` and ``config`` are given; ``config`` is not a
                data config; a required value is missing; or a split, selection or mode is invalid
                for the store.
            TypeError: ``path`` is combined with ``config_dirs`` or config parameters; a parameter
                is not a Data parameter (loading and trainer settings belong to operations); or a
                value is ``None`` where only omission is allowed, or has the wrong type.
            KeyError: A configured species is not in the store.
            FileNotFoundError: No Zarr store exists at the path.
            MissingAnnotationError: A species has no registered tracks annotation.
            InvalidAnnotationError: A tracks annotation does not match the target's tracks.
        """
        if path is not None and config is not None:
            _fail(ValueError, "Data takes either a store path or config=, not both.")
        if config is not None:
            label = f"Data(config={config!r})"
            settings = _compose_data_config(config, config_params, _capture_config_context(config_dirs))
            dataset = open_dataset(local_source(settings["zarr_root"]))
            species, positions, split = resolve_view(dataset, settings, label=label)
            self._bind(dataset, species, positions, {}, split=split, owner=None)
            return
        if path is None:
            _fail(ValueError, "Data needs a dataset store path, for example Data('dataset.zarr').")
        if config_dirs is not _OMITTED or config_params:
            _fail(
                TypeError,
                "Data(path) opens the whole store and takes no config_dirs or config parameters; narrow it "
                "with select, isel or split, or declare Data(config=..., zarr_root=path, ...).",
            )
        dataset = open_dataset(local_source(path))
        self._bind(dataset, dataset.species, {}, {}, split=None, owner=None)

    def _bind(
        self,
        dataset: RegRexDataset,
        species: tuple[SpeciesInfo, ...],
        positions: Mapping[AxisName, npt.NDArray[np.intp]],
        annotations: dict[tuple[str, AxisName], pd.DataFrame],
        *,
        split: SplitChoice | None,
        owner: MemoryStore | None,
    ) -> None:
        self._dataset = dataset
        self._species_infos = species
        self._positions = dict(positions)
        self._annotations = annotations
        self._split = split
        self._owner = owner

    def _view(
        self,
        species: tuple[SpeciesInfo, ...],
        positions: Mapping[AxisName, npt.NDArray[np.intp]],
        split: SplitChoice | None | _Omitted = _OMITTED,
    ) -> Data:
        """Share full-species annotation frames; carry the split only within the same species."""
        view = object.__new__(type(self))
        same = species == self._species_infos
        if isinstance(split, _Omitted):
            split = self._split if same else None
        view._bind(self._dataset, species, positions, self._annotations, split=split, owner=self._owner)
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
        key = (info.name, axis)
        frame = self._annotations.get(key)
        if frame is None:
            frame = resolve(self._dataset.store_path, info.name, axis).read()
            # to_frame labels rows by stored position; take() and boolean selection rely on it.
            assert frame.index.equals(pd.RangeIndex(len(frame))), frame.index
            self._annotations[key] = frame
        positions = self._positions.get(axis)
        return frame if positions is None else frame.take(positions)

    def _annotation(self, axis: AxisName) -> pd.DataFrame:
        return self._frame(axis, axis).copy()

    def _select_axes(
        self,
        tracks: _Selection | None,
        sequences: _Selection | None,
        accessor: str,
    ) -> Data:
        """Narrow this single-species view by track and sequence selectors, relative to its rows."""
        if tracks is None and sequences is None:
            return self
        positions = dict(self._positions)
        selectors: tuple[tuple[AxisName, _Selection | None], ...] = (
            ("tracks", tracks),
            ("sequences", sequences),
        )
        for axis, selector in selectors:
            if selector is None:
                continue
            frame = self._frame(axis, accessor)
            label = f"[{self._species_infos[0].name}] Data.{accessor}"
            selected = np.array(_selected_labels(frame, selector, axis=axis, label=label), dtype=np.intp)
            selected.flags.writeable = False
            positions[axis] = selected
        return self._view(self._species_infos, positions)

    def _rows(self, axis: AxisName) -> npt.NDArray[np.intp] | slice:
        return self._positions.get(axis, slice(None))

    def _species_group(self) -> zarr.Group:
        return species_group(open_store(self._dataset.store_path), self._species_infos[0].name)

    def _count(self, axis: AxisName) -> int:
        """Selected rows of ``axis`` in this single-species view, from positions or metadata only."""
        positions = self._positions.get(axis)
        if positions is not None:
            return len(positions)
        info = self._species_infos[0]
        return info.n_tracks_data if axis == "tracks" else info.n_samples

    def _full_axis(self, axis: AxisName) -> bool:
        positions = self._positions.get(axis)
        if positions is None:
            return True
        info = self._species_infos[0]
        size = info.n_tracks_data if axis == "tracks" else info.n_samples
        # Positions are already unique and in bounds; a full increasing selection is identity.
        return len(positions) == size and bool(np.all(positions[1:] > positions[:-1]))

    def _target_entries(self, accessor: str, *, require_declared: bool) -> dict[str, dict[str, object]]:
        """Describe each target array of this single-species view from metadata only.

        Undeclared arrays report ``kind: None``, or fail when ``require_declared``.
        """
        info = self._single_species(accessor)
        return describe_targets(
            self._species_group(),
            species=info.name,
            store_path=self._dataset.store_path,
            target_arrays=info.target_arrays,
            declared=info.target_metadata,
            num_tracks=self._count("tracks"),
            require_declared=require_declared,
        )

    def _stranded(self, accessor: str) -> bool:
        """Whether any selected track declares ``+`` or ``-``; requires a declared strand column."""
        info = self._single_species(accessor)
        column = info.strand_variable
        if column is None:
            _fail(
                ValueError,
                f"[{info.name}] strandedness is undeclared; declare it with "
                "Data.from_arrays(..., track_roles={column: 'strand'}) or, for a stored dataset, register a "
                "tracks variable with role 'strand' via regrex.data.storage.annotation_access.add_annotation_variable("
                f"store, {info.name!r}, 'tracks', 'strand', values, description=..., role='strand'), one '+', "
                "'-' or '.' per track, as the only writer while nothing reads the store. Strand is never inferred.",
            )
        values = self._frame("tracks", accessor)[column]
        return bool((values != UNSTRANDED).any())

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
        sequence_roles: Mapping[str, Literal["split"]] | _Omitted = _OMITTED,
        track_roles: Mapping[str, Literal["strand"]] | _Omitted = _OMITTED,
    ) -> Data:
        """Declare one species group of in-memory data from explicitly supplied metadata.

        Args:
            seq: Canonically encoded integer DNA, shape ``(N, L)``.
            targets: Numeric targets, shape ``(N, output_bins, C)``, or named
                arrays of that shape. Target kind must be declared, not inferred.
            tracks: Track annotations with explicit ``track_id`` values for the C tracks.
            sequences: Annotations for N rows with unique row IDs and, optionally, real
                chromosome/start/end coordinates. The loader-reserved geometry names
                ``left_pad``, ``right_pad``, ``tgt_n_left_invalid`` and
                ``tgt_n_right_invalid`` are rejected.
            species: Species label for this group of arrays and annotations.
            target_metadata: Metadata keyed by target array name. An unnamed target
                array uses ``"target"``; categorical targets require ``class_order``.
            duplicate_sequence_policy: DNA duplicate policy. ``"auto"`` permits
                equal DNA only when every duplicate row has a complete real and
                distinct chromosome/start/end coordinate tuple, since short
                sequences at distinct genomic loci can match; it rejects
                coordinate-free and same-locus duplicates. ``"allow"`` and
                ``"reject"`` explicitly override that policy.
            sequence_roles: Sequences columns declared as splits, ``{column: "split"}``; each
                holds ``train``/``val``/``test``/``unassigned``. Omitted declares none.
            track_roles: At most one tracks column declared as strand, ``{column: "strand"}``,
                holding ``+``, ``-`` or ``.`` per track. Omitted declares none.

        The arrays and tables are written to a new store in this process's memory under the
        same rules as a stored dataset, so later changes to the caller's inputs do not affect
        the result. DNA is stored as ``int8`` and read back as ``int64``; targets keep their
        dtype. Annotation rows keep their order and are relabelled by position; the
        ``DataFrame`` index is ignored, and IDs come only from the ``track_id`` and ``id``
        columns. Other columns must be int, float, bool or str. A column named ``split`` or
        ``fold`` has no role unless declared, so roles are never inferred from names.
        Construction needs no split; training composition requires one. No split is generated
        and targets are not normalized. Values are never used to infer kind, class order,
        strand or species. The result cannot be pickled or sent to another process.

        Raises:
            TypeError: An input has the wrong type or dtype, for example one-hot or float DNA,
                or ``sequence_roles``/``track_roles`` is not a mapping, including ``None``.
            ValueError: A shape, encoding, target name, species or metadata entry is invalid,
                rows or tracks are misaligned, a role names an unknown, ID or coordinate column
                or another role, or sequences use a reserved geometry name. A ``target`` array is
                required.
            InvalidAnnotationError: IDs are missing, repeated or not strings, a column has an
                unsupported type, coordinates are partial or invalid, duplicate DNA violates
                ``duplicate_sequence_policy``, a declared column holds values its role does not
                allow, or several tracks columns declare strand.
            MemoryError: The inputs would not fit in available memory; nothing is written.
        """
        label = f"[{species}] Data.from_arrays"
        dna = _as_numpy(seq, "seq", label=label)
        supplied = targets.items() if isinstance(targets, Mapping) else (("target", targets),)
        arrays = {name: _as_numpy(value, f"target {name!r}", label=label) for name, value in supplied}
        store = build_memory_store(
            dna,
            arrays,
            tracks=tracks,
            sequences=sequences,
            species=species,
            target_metadata=target_metadata,
            duplicate_sequence_policy=duplicate_sequence_policy,
            sequence_roles={} if isinstance(sequence_roles, _Omitted) else sequence_roles,
            track_roles={} if isinstance(track_roles, _Omitted) else track_roles,
            label="Data.from_arrays",
        )
        data = cls(store.url)
        data._owner = store
        return data

    @classmethod
    def from_bigwigs(
        cls,
        *,
        regions: str | Path | pd.DataFrame,
        genome: str | Path,
        bigwigs: Mapping[str, str | Path],
        species: str,
        sequence_length: int,
        target_length: int | None = None,
        bin_size: int | None = None,
        target_alignment: TargetAlignment = "bin_grid",
        aggregation_method: Literal["mean", "sum"] = "mean",
        shift_pad: int = 0,
        chrom_mapping: Mapping[str, str] | None = None,
        target_metadata: Mapping[str, TargetMetadata] | None = None,
        track_strands: Mapping[str, str] | None = None,
        batch_size: int = 64,
        n_workers: int = 1,
        chunk_size: int = 8,
        output: str | Path | None = None,
    ) -> Data:
        """Build one species from FASTA, regions and bigWigs, in memory unless ``output`` is supplied.

        Args:
            regions: BED path (first three columns) or DataFrame with exactly
                ``chromosome``, ``start`` and ``end``. Coordinates are 0-based, half-open;
                input order is preserved. IDs derive from adjusted coordinates, which
                must be unique. Unknown FASTA chromosomes are skipped with a warning.
            genome: FASTA path. pyfaidx may create its adjacent ``.fai`` index.
            bigwigs: Track name to bigWig path; mapping order defines the target track axis.
            species: Single species group name.
            sequence_length: Model-input length ``L``, excluding stored shift flanks.
            target_length: Central scoring width in bp; defaults to ``sequence_length``
                when ``bin_size`` is given. If both are omitted, score each original BED
                region as one bin instead.
            bin_size: Width of each output bin; required when ``target_length`` is given.
            target_alignment: ``bin_grid`` aligns whole bins; ``bp_centered`` centers
                the scoring region in bases, including scalar targets.
            aggregation_method: Mean or sum signal within each bin. Uncovered bases
                contribute zero; means divide by the full bin width.
            shift_pad: Extra stored bases on either side for later stochastic shifts.
            chrom_mapping: Optional chromosome-name mapping for stored annotations/IDs.
            target_metadata: Optional declaration for ``"target"``; omitted kind remains unknown.
            track_strands: Optional complete track-to-strand mapping; omitted strands remain unknown.
            batch_size: Rows extracted per batch, independent of storage chunks.
            n_workers: bigWig extraction processes; only the parent writes the destination.
            chunk_size: Storage row chunk size; does not change biological values.
            output: New local store path for direct, bounded-batch disk construction.
                Omit for a process-owned in-memory store, with no temporary dataset files.

        Returns:
            A single-species Data with integer DNA ``(N, L)`` at access time and targets
            ``(N, output_bins, C)``. Padding counts, stored shift flanks, target geometry
            and provenance follow the same builder used by the configuration/CLI path.
            No split, normalization or specificity annotation is created. In-memory
            views retain their store owner and cannot be sent to another process;
            use ``to_zarr`` or construct with ``output`` before multiprocessing.

        Raises:
            ValueError: Invalid coordinates, geometry, parameters, duplicate adjusted
                regions or declarations. Signal extraction errors propagate.
            FileExistsError: The destination exists; it is never overwritten.
            MemoryError: Estimated memory does not fit. No automatic disk fallback occurs.

        Failed builds remove their private destination. Disk publication is staged and
        requires one exclusive writer. Memory estimates are not hard process limits;
        disk builds retain region annotations in RAM but never all DNA/target values.
        Signal extraction uses pybigtools: bounded temporary BED files for scalar
        targets (also for memory builds), and bounded exact raw reads for profiles.
        """
        from regrex.data.preparation.zarr_build import write_species

        if not isinstance(bigwigs, Mapping) or not bigwigs:
            _fail(ValueError, "bigwigs must be a nonempty mapping of track names to paths.")
        paths = {track: str(path) for track, path in bigwigs.items()}
        owner = MemoryStore() if output is None else None
        destination = (
            nullcontext(owner.url) if owner is not None else new_store_destination(output, label="Data.from_bigwigs")
        )
        try:
            with destination as source:
                root = zarr.open_group(str(source), mode="a")
                write_species(
                    root=root,
                    name=species,
                    fasta_path=str(genome),
                    bed_path=regions,
                    bigwigs=paths,
                    L=sequence_length,
                    bin_size=bin_size,
                    B=batch_size,
                    target_length=target_length,
                    chunk_size=chunk_size,
                    agg_name=aggregation_method,
                    n_workers=n_workers,
                    chrom_mapping=dict(chrom_mapping) if chrom_mapping is not None else None,
                    shift_pad=shift_pad,
                    target_alignment=target_alignment,
                    target_metadata=target_metadata,
                    track_strands=track_strands,
                )
                data = cls(str(source))
                data._owner = owner
            return data if output is None else cls(output)
        except BaseException:
            logger.error("Data.from_bigwigs failed; no new dataset was published.")
            if owner is not None:
                owner.close()
            raise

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
        ``select`` for IDs or boolean Series. Bounds are checked against metadata counts or
        the current selection, without reading annotations or stored values. Full sequence
        annotation/DNA verification is deferred until ``sequences`` access or selection by
        sequence IDs/boolean Series; ``isel(...).preview()`` does not trigger it.

        Raises:
            ValueError: The view has several species, or a position is repeated.
            IndexError: A position is negative or not below the current row count.
            TypeError: The positions are not a sequence of integers.
        """
        info = self._single_species("isel(tracks=..., sequences=...)")
        positions = dict(self._positions)
        selectors: tuple[tuple[AxisName, _Positions | None], ...] = (("tracks", tracks), ("sequences", sequences))
        for axis, selector in selectors:
            if selector is None:
                continue
            count = self._count(axis)
            rows = np.array(
                check_positions(
                    selector,
                    count,
                    axis=axis,
                    label=f"[{info.name}] Data.isel",
                    within=f"this view of {count} {axis}",
                    hint=f"Use data.select({axis}=...) for IDs or a boolean Series.",
                ),
                dtype=np.intp,
            )
            current = self._positions.get(axis)
            selected = rows if current is None else current[rows]
            selected.flags.writeable = False
            positions[axis] = selected
        return self._view(self._species_infos, positions)

    def split(self, column: str) -> Data:
        """Return a new view that chooses the sequences column ``column`` as its partition.

        The column must carry role ``split`` (see ``split_options``); roles are declared, never
        inferred from a column's name. Every selected row is kept with its ``train``/``val``/
        ``test``/``unassigned`` assignment; nothing is generated or filtered. Choosing a split
        on a view that has one replaces it in the new view. Later selections keep the split.
        Reads metadata only; rows' assignments are read and checked when values are loaded.
        A chromosome partition needs explicit chromosome lists, declared through
        ``Data(config=..., split_config={"method": "chromosome", ...})``.

        Raises:
            ValueError: The view has several species, ``column`` is not a declared split
                column of the selected species, or is ``"chromosome"``.
            TypeError: ``column`` is not a str.
        """
        info = self._single_species("split")
        choice = annotation_split(info, column, label=f"Data.split({column!r})")
        return self._view(self._species_infos, self._positions, choice)

    def load(self) -> Data:
        """Return a new in-memory Data containing only the current selection."""
        _unsupported("Data.load")

    def to_zarr(self, path: str | Path) -> Data:
        """Persist this single-species view's rows and tracks as a new store; return a Data backed by it.

        The selected sequences and tracks are written in view order to a new store at ``path``
        with their IDs, annotation values and variable metadata (descriptions, roles, attrs), the
        loader geometry counts, the declared target metadata and the source's duplicate policy.
        Stored ``seq`` rows are copied whole with their ``shift_pad`` attribute, so the model-input
        window and its masks are the same as in the source; the target array keeps its bin-geometry
        attrs and a track-aligned name list narrowed to the selection. Nothing is prepared again:
        no split is generated, no ID renumbered, no padding reclassified. The source store is only read and ``self`` is unchanged. The new store is
        written into a hidden sibling directory and renamed into place after every write
        succeeds, so a failure leaves nothing at ``path``. The provenance of the new annotations
        names the source store, species, annotation digests and the selection counts, and
        carries the source annotations' own provenance.

        The returned Data opens the new store and keeps this view's split choice; reopen it later
        with ``Data(path)``. Values are read into memory for the selection before writing.

        Raises:
            ValueError: The view has several species (select one first); ``path`` is a URL; the
                species holds derived ``target__*`` arrays, whose materialization records cannot
                be carried to a selection; the ``target`` kind is undeclared; a categorical
                ``target`` is exported with narrowed or reordered tracks; or the target array
                carries attrs whose meaning under a narrowed or reordered track selection is unknown.
            FileExistsError: ``path`` exists.
            MemoryError: The selected values do not fit in available memory; nothing is written.
        """
        info = self._single_species("to_zarr")
        label = f"[{info.name}] Data.to_zarr"
        require_new_store_path(path)  # before any value is read
        publication = publication_from_store_view(
            self._dataset.store_path,
            info.name,
            sequences=self._positions.get("sequences"),
            tracks=self._positions.get("tracks"),
            label=label,
        )
        publish_new_store(path, publication, label=label)
        persisted = Data(path)
        if self._split is None:
            return persisted
        return persisted._view(persisted._species_infos, persisted._positions, self._split)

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

    def sequence_inputs(self) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_], tuple[str, ...]]:
        """Read integer DNA, biological-content masks and IDs in this view's selected order.

        Returns caller-owned ``int64`` sequences and boolean ``content_mask`` arrays of
        shape ``(B, input_length)``, and a tuple of sequence IDs. Like ``seq()``, this
        removes stored ``shift_pad`` flanks without random cropping or augmentation.
        Masks use the padding annotation shared with training loading, never nucleotide
        values: ambiguous N can be content and concrete bases can be fill. Without padding
        metadata an unflanked store is all content; flanked stores require both central
        and stored-window padding metadata. Select one species before calling.
        """
        info = self._single_species("sequence_inputs")
        return read_sequence_inputs(
            self._species_group(),
            self._frame("sequences", "sequence_inputs"),
            self._rows("sequences"),
            label=f"[{info.name}]",
        )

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
            array: Stored target array name, ``"target"`` or a ``"target__*"`` name. A derived
                array with a materialization record is checked against it, track order included.

        Returns:
            A caller-owned NumPy array holding every selected row for every selected track, in
            selection order, with the stored dtype. ``output_bins`` is the array's own bin count.

        Raises:
            KeyError: ``array`` is not stored for this species, or a requested ID is unknown.
            ValueError: ``array`` does not have shape ``(N, output_bins, C)`` aligned with the
                sequences and tracks annotations, or its materialization record disagrees with
                the array or the tracks annotation's order; axes are never remapped or broadcast.
            MemoryError: The estimated array allocation exceeds detected available memory.
        """
        info = self._single_species("target")
        view = self._select_axes(tracks, sequences, "target")
        group = view._species_group()
        if array != "target":
            view._frame("tracks", "target")  # loads and caches the verified tracks annotation
            stored_track_ids = view._annotations[info.name, "tracks"][TRACKS.id_name].tolist()
            verify_materialization(group, array, track_names=stored_track_ids)
        return read_target(group, array, view._rows("sequences"), view._rows("tracks"), label=f"[{info.name}]")

    def to_xarray(self) -> xr.Dataset:
        """Return a lazy signal dataset with sequence, bin and track dimensions."""
        _unsupported("Data.to_xarray")

    def compute_specificity(
        self,
        *,
        method: SpecificityMethod = "gini",
        rule: Literal["std"] = "std",
        std_threshold: float = 1.0,
        aggregator: Literal["mean_all", "max"] = "mean_all",
        chunk_size: int = 8192,
        persist: bool = True,
        overwrite: bool = False,
    ) -> tuple[pd.DataFrame, dict]:
        """Return specificity scores and publish them to the Zarr store by default.

        Scores use exactly the selected tracks, and the standard-deviation cutoff
        uses only selected sequences with fully valid target windows, in view order.
        Target-invalid rows keep their IDs with a NaN score and a false flag. Targets are read in
        batches of at most ``chunk_size`` rows; ID/annotation validation may scan the
        full species. Negative values are clipped to zero; zero-signal rows score zero.

        Args:
            method: Gini inequality with a small offset, or maximum/sum proportion.
            rule: Threshold rule; currently ``std`` only.
            std_threshold: Finite number of population standard deviations above the mean.
            aggregator: Mean or maximum over output bins before scoring tracks.
            chunk_size: Positive maximum number of target rows read per batch.
            persist: Publish scores and flags for a full species in a persistent store.
                Use ``False`` for in-memory data, subset views or read-only scoring.
            overwrite: Allow replacing existing specificity annotations when publishing.

        Returns:
            A frame with ``id``, ``specificity``, ``method`` and ``is_specific``,
            plus parameters, selected track IDs and population statistics.

        Raises:
            ValueError: Multiple species, empty row/track selection, non-finite
                targets, or invalid scoring parameters.
        """
        from regrex.data.targets.specificity import score_specificity

        info = self._single_species("compute_specificity")
        if persist and (self._owner is not None or not self._full_axis("sequences") or not self._full_axis("tracks")):
            _fail(
                ValueError,
                "Persist specificity on a stored species with all rows and tracks in store order, "
                "or pass persist=False for read-only scoring.",
            )
        if overwrite and not persist:
            _fail(ValueError, "Specificity overwrite requires persist=True.")
        if persist:
            # Inspect the current generation, even if an independently opened view wrote it.
            frame = resolve(self._dataset.store_path, info.name, "sequences").read()
            existing = {"specificity_score", "is_specific"}.intersection(frame)
            if existing and not overwrite:
                _fail(
                    InvalidAnnotationError, f"Sequence annotation already has {sorted(existing)}; pass overwrite=True."
                )
        else:
            frame = self._frame("sequences", "compute_specificity")
        ids = frame["id"].to_numpy()
        valid = _valid_target_rows(frame, info.output_bins, label=f"[{info.name}]")
        track_ids = self.tracks["track_id"].tolist()
        if not track_ids:
            _fail(ValueError, "Specificity requires at least one selected track.")
        digest = hashlib.sha256()

        def read_chunk(start: int, stop: int) -> np.ndarray:
            values = np.asarray(self.isel(sequences=range(start, stop)).target())
            if persist:
                digest.update(values.astype("<f8", copy=False).tobytes())
            return values

        scores, metadata = score_specificity(
            ids,
            read_chunk,
            valid_rows=valid,
            method=method,
            rule=rule,
            std_threshold=std_threshold,
            aggregator=aggregator,
            chunk_size=chunk_size,
        )
        metadata.update(
            species=info.name,
            track_ids=track_ids,
            population="selected sequences with fully valid targets",
            zarr_root=self._dataset.store_path if self._owner is None else None,
        )
        if persist:
            set_annotation_variables(
                self._dataset.store_path,
                info.name,
                "sequences",
                {
                    "specificity_score": AnnotationVariable(
                        scores["specificity"].to_numpy(),
                        description="Specificity across source target tracks.",
                        attrs={
                            "method": method,
                            "source": "target",
                            "aggregator": aggregator,
                            "track_ids": track_ids,
                            "target_values_sha256": digest.hexdigest(),
                            "valid_rows_sha256": hashlib.sha256(valid.tobytes()).hexdigest(),
                        },
                    ),
                    "is_specific": AnnotationVariable(
                        scores["is_specific"].to_numpy(),
                        description="Whether specificity_score exceeds the population threshold.",
                        attrs={"source": "specificity_score", "rule": rule, "threshold": metadata["score_threshold"]},
                    ),
                },
                produced_by="Data.compute_specificity",
                overwrite=overwrite,
            )
            self._annotations.pop((info.name, "sequences"), None)
        return scores, metadata

    def fit_peak_normalization(
        self,
        *,
        input_space: str,
        output_space: str,
        fit_scope: Literal["dataset", "train"],
        fit_population: str,
        peak_threshold: float = 0.0,
        gini_std_threshold: float = 1.0,
        top_k_percent: float = 0.01,
        chunk_size: int = 8192,
        return_weights: bool = False,
        overwrite: bool = False,
    ) -> dict[str, float] | None:
        """Fit and save per-track weights from saved scores and scalar Zarr targets.

        Call ``compute_specificity(method="gini", persist=True)`` on the full
        species first. For training-only fitting, select training rows on this
        view yourself; the split declaration alone does not filter rows. All
        tracks must remain in store order. The cutoff is recomputed over valid
        selected rows from the saved numerical scores, not the ``is_specific``
        flags. One fitted stage record per species is saved in Zarr metadata;
        source targets and annotations are unchanged. Pass ``return_weights=True``
        to also return the weights keyed by track ID, or ``overwrite=True`` to
        replace an existing fit. Run as the only writer with no concurrent readers.
        """
        import torch

        from regrex.data.targets.peak_normalization import PeakNormalizationFitter
        from regrex.data.targets.target_processing import TargetChunk

        info = self._single_species("fit_peak_normalization")
        if self._owner is not None or not self._full_axis("tracks"):
            _fail(ValueError, "Peak normalization requires a stored species with all tracks in store order.")
        if fit_scope == "dataset" and not self._full_axis("sequences"):
            _fail(ValueError, "Dataset-wide normalization requires the full species view.")
        if fit_scope == "train" and "sequences" not in self._positions:
            _fail(ValueError, "Training-only normalization requires explicitly selecting the training rows.")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            _fail(ValueError, "Peak normalization chunk_size must be a positive integer.")
        group = self._species_group()
        if _PEAK_NORMALIZATION_ATTR in group.attrs and not overwrite:
            _fail(
                FileExistsError, "Peak normalization is already fitted for this species; pass overwrite=True to refit."
            )
        target = group["target"]
        if not isinstance(target, zarr.Array) or target.shape[1] != 1:
            _fail(ValueError, "Peak normalization requires scalar targets with one output bin.")
        track_ids = tuple(self.tracks["track_id"])
        ref = resolve(self._dataset.store_path, info.name, "sequences")
        annotations = ref.dataset()
        score = annotations.get("specificity_score")
        hint = 'Run Data.compute_specificity(method="gini", persist=True, overwrite=True) on the full species.'
        if score is None:
            _fail(ValueError, f"No saved specificity scores. {hint}")
        method = score.attrs.get("method")
        expected_digest = score.attrs.get("target_values_sha256")
        if (
            method not in ("gini", "proportion")
            or score.attrs.get("source") != "target"
            or score.attrs.get("track_ids") != list(track_ids)
            or not isinstance(expected_digest, str)
        ):
            _fail(ValueError, f"Saved specificity scores lack matching target provenance. {hint}")

        frame = ref.read()
        valid = _valid_target_rows(frame, 1, label=f"[{info.name}]")
        if score.attrs.get("valid_rows_sha256") != hashlib.sha256(valid.tobytes()).hexdigest():
            _fail(ValueError, f"Saved specificity scores lack matching target validity. {hint}")
        digest = hashlib.sha256()
        for start in range(0, target.shape[0], chunk_size):
            values = read_target(group, "target", slice(start, start + chunk_size), slice(None), label=f"[{info.name}]")
            digest.update(values.astype("<f8", copy=False).tobytes())
        if digest.hexdigest() != expected_digest:
            _fail(ValueError, f"Saved specificity scores are stale: source target values changed. {hint}")

        rows = self._positions.get("sequences")
        if rows is None:
            rows = np.arange(target.shape[0], dtype=np.intp)
        selected_rows = rows[valid[rows]]
        scores = frame["specificity_score"].to_numpy(dtype=np.float64)[selected_rows]

        class StoredSource:
            target_space = input_space
            track_names = track_ids

            def iter_chunks(self) -> Iterator[TargetChunk]:
                for start in range(0, len(selected_rows), chunk_size):
                    batch = selected_rows[start : start + chunk_size]
                    values = read_target(group, "target", batch, slice(None), label=f"[{info.name}]")
                    yield TargetChunk(torch.from_numpy(values))

        fitted = PeakNormalizationFitter(
            input_space=input_space,
            output_space=output_space,
            fit_scope=fit_scope,
            fit_population=fit_population,
            peak_threshold=peak_threshold,
            gini_std_threshold=gini_std_threshold,
            top_k_percent=top_k_percent,
        ).fit(StoredSource(), specificity_scores=scores, specificity_method=method)

        from regrex.data.storage.validation import invalidate_validation

        writer = open_store(self._dataset.store_path, mode="a")
        invalidate_validation(writer)
        species_group(writer, info.name).attrs[_PEAK_NORMALIZATION_ATTR] = cast("JSON", fitted.record.to_dict())
        if return_weights:
            return dict(zip(fitted.record.track_names, fitted.weights, strict=True))
        return None

    def normalized_target(self, *, chunk_size: int = 8192) -> npt.NDArray[np.generic]:
        """Read selected scalar targets using weights saved in this Zarr species.

        The result contains all selected rows; temporary target buffers hold at
        most ``chunk_size`` rows. All tracks must be in store order.
        Invalid bins retain their stored values. No fitting or writing occurs.
        """
        import torch

        from regrex.data.targets.peak_normalization import PeakNormalization
        from regrex.data.targets.target_processing import TargetChunk, TargetPipeline, TargetStageRecord

        info = self._single_species("normalized_target")
        if self._owner is not None or not self._full_axis("tracks"):
            _fail(ValueError, "Normalized targets require a stored species with all tracks in store order.")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            _fail(ValueError, "Normalized target chunk_size must be a positive integer.")
        group = self._species_group()
        record = group.attrs.get(_PEAK_NORMALIZATION_ATTR)
        if record is None:
            _fail(ValueError, "No fitted peak normalization in Zarr. Run Data.fit_peak_normalization() first.")
        if not isinstance(record, Mapping):
            _fail(ValueError, "Invalid fitted peak normalization metadata in Zarr.")
        fitted = PeakNormalization(TargetStageRecord.from_dict(record))
        if fitted.record.track_names != tuple(self.tracks["track_id"]):
            _fail(ValueError, "Saved normalization track order does not match the store; refit peak normalization.")
        target = group.get("target")
        if not isinstance(target, zarr.Array) or target.shape[1] != 1:
            _fail(ValueError, "Normalized targets require scalar targets with one output bin.")
        valid = _valid_target_rows(self._frame("sequences", "normalized_target"), 1, label=f"[{info.name}]")
        rows = self._positions.get("sequences")
        n_rows, n_tracks = len(valid), len(fitted.weights)
        dtype = np.dtype(target.dtype)
        # Budget the output plus a masked batch (source, gather, scatter and cast)
        # and the float64 multiplication buffers, not just the raw target read.
        batch_values = min(n_rows, chunk_size) * n_tracks
        require_memory(
            n_rows * n_tracks * dtype.itemsize
            + batch_values * (4 * dtype.itemsize + 2 * np.dtype(np.float64).itemsize),
            what=f"[{info.name}] normalized target result and batch workspace",
            remedy="select fewer sequences or reduce chunk_size",
        )
        result = np.empty((n_rows, 1, n_tracks), dtype=dtype)
        pipeline = TargetPipeline([fitted])
        for start in range(0, n_rows, chunk_size):
            batch = slice(start, min(start + chunk_size, n_rows))
            values = read_target(
                group, "target", batch if rows is None else rows[batch], slice(None), label=f"[{info.name}]"
            )
            chunk = TargetChunk(torch.from_numpy(values), torch.from_numpy(valid[batch, None]))
            result[batch] = pipeline.forward_chunk(chunk).values.numpy()
        return result

    def preview(self) -> Mapping[str, object]:
        """Describe every species in this view from metadata, without reading stored values.

        Returns a new mapping with ``source`` (``"store"`` or ``"memory"``), the store ``path``
        (``None`` for memory) and, per species, the selected ``num_sequences`` and
        ``num_tracks``, ``input_length``, ``target_metadata`` (as the property, with
        ``kind: None`` when undeclared), ``split_options``, ``stranded`` (``None`` when
        undeclared), ``has_target_mask`` and ``undeclared``, the names of undeclared fields such
        as ``"target_metadata.target.kind"`` or ``"stranded"``, and the chosen ``split`` as a
        ``split_config`` mapping (``None`` when none is chosen). No species selection is needed.
        Stored ``seq``, ``target``, ``id`` and sequence annotation values are never read; the
        verified tracks annotation is read only when a strand role is declared.
        """
        if len(self._species_infos) == 1:
            views: list[Data] = [self]
        else:
            # Track/sequence positions exist only on single-species views.
            views = [self._view((info,), {}) for info in self._species_infos]
        return {
            "source": "store" if self._owner is None else "memory",
            "path": self._dataset.store_path if self._owner is None else None,
            "species": {view._species_infos[0].name: view._preview_species() for view in views},
        }

    def _preview_species(self) -> dict[str, object]:
        entries = self._target_entries("preview", require_declared=False)
        undeclared = [f"target_metadata.{name}.kind" for name, entry in entries.items() if entry["kind"] is None]
        stranded: bool | None = None
        if self._species_infos[0].strand_variable is None:
            undeclared.append("stranded")
        else:
            stranded = self._stranded("preview")
        return {
            "num_sequences": self._count("sequences"),
            "num_tracks": self._count("tracks"),
            "input_length": self.input_length,
            "target_metadata": entries,
            "split_options": self.split_options,
            "stranded": stranded,
            "has_target_mask": self.has_target_mask,
            "undeclared": tuple(undeclared),
            "split": None if self._split is None else self._split.to_config(),
        }

    def describe(self, *, num_workers: int = 0) -> pd.DataFrame:
        """Read all selected values in chunks for per-track statistics; default to no worker processes."""
        _unsupported("Data.describe")

    @property
    def config(self) -> Mapping[str, object]:
        """Return a new ``data`` config mapping that replays this view of a persistent store.

        Holds the absolute local store path (URIs unchanged) as ``zarr_root``, ``mode`` and
        ``species``, the chosen ``split_config`` and, when tracks or sequences are selected, a
        ``selection`` with their stored row positions in view order, bound to this store and
        species. An empty list selects no rows; an omitted axis selects all. Saved as
        ``data/<name>.yaml`` in a config directory, ``Data(config=name, config_dirs=[...])``
        replays the same rows, tracks, order and split. The mapping is the caller's to change.
        Strings are escaped for literal OmegaConf resolution on YAML replay; use
        ``preview()['path']`` for the literal opened path. Reads metadata only.

        Raises:
            ValueError: This Data is held in memory, so no persistent path replays it.
        """
        return view_config(self._dataset.store_path, self.species, self._positions, self._split, label="Data.config")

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
        categorical targets, ``class_order``, plus the array's ``output_bins``, the selected
        ``num_tracks`` (C) and, for derived arrays with a published materialization record,
        ``processing`` (``source_array``, ``input_space``, ``output_space``,
        ``pipeline_fingerprint``). No normalization strategy or scientific kind is inferred.
        Each call returns new mappings, read from metadata only.

        Raises:
            ValueError: A stored target array has no declared kind; the message names the
                arrays and the ``publish_target_metadata`` call that declares them.
        """
        return self._target_entries("target_metadata", require_declared=True)

    @property
    def split_options(self) -> tuple[str, ...]:
        """Return declared split choices; loading never generates splits.

        ``"chromosome"`` comes first when the sequences carry coordinates, then the sorted
        columns with role ``split`` (``sequence_roles`` for ``from_arrays``). Empty means no
        split is declared yet.
        """
        return self._single_species("split_options").split_options

    @property
    def input_length(self) -> int:
        """Return the selected species' sequence length L."""
        return self._single_species("input_length").input_length

    @property
    def stranded(self) -> bool:
        """Report whether any selected track declares strand ``+`` or ``-``; no tracks means ``False``.

        Reads the verified tracks annotation's ``strand``-role variable (``track_roles`` for
        ``from_arrays``).

        Raises:
            ValueError: No strand role is declared; the message names the call that declares it.
        """
        return self._stranded("stranded")

    @property
    def has_target_mask(self) -> bool:
        """Report whether the data declares per-row geometric target validity, without masking.

        True when the sequence annotation has all of ``left_pad``, ``right_pad``,
        ``tgt_n_left_invalid`` and ``tgt_n_right_invalid``, so the loader emits ``target_mask``.
        This is a capability read from variable names, not a scan for invalid bins or NaN
        values. ``False`` means no explicit geometric mask is provided and training derives one
        from ``content_mask``. ``from_arrays`` rejects these names, so its Data reports ``False``.
        """
        return self._single_species("has_target_mask").has_target_invalidity
