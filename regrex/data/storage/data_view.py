"""Selection, split and replayable-configuration rules for views of a stored dataset.

A view is one store, an ordered tuple of species, the stored row positions selected on each
axis of a single species (an absent axis is unselected) and an optional split choice. These
rules read store metadata only: no ``seq``, ``target`` or ``id`` chunks and no annotation
values. Membership of rows in a split is resolved where values are read, by the loader.

The replayable form is a plain mapping in the ``data`` config group's vocabulary::

    zarr_root: /abs/path/dataset.zarr   # local paths are absolute; URIs keep their scheme
    mode: single-species                # or multi-species, with a list of species
    species: Homo_sapiens
    split_config: {method: annotation, column: fold_0}
    selection:                          # only when an axis is selected
      zarr_root: /abs/path/dataset.zarr # the source the positions belong to
      species: Homo_sapiens
      tracks: [2, 0]                    # stored row positions, in view order
      sequences: []                     # empty selects no rows; omitted selects all

``selection`` repeats the source so positions are never applied to another store or species,
even when ``zarr_root`` or ``species`` is overridden on replay.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from regrex.data.storage.annotations import ROLE_SPLIT, AxisName
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import is_remote

if TYPE_CHECKING:
    import numpy.typing as npt

    from regrex.data.storage.dataset import RegRexDataset, SpeciesInfo

logger = setup_logger(__name__)

SINGLE_SPECIES = "single-species"
MULTI_SPECIES = "multi-species"
_AXES: tuple[AxisName, ...] = ("tracks", "sequences")
_ANNOTATION = "annotation"
_CHROMOSOME = "chromosome"
_CHROMOSOME_KEYS = ("train_chroms", "val_chroms", "test_chroms")
_AUTO = "auto"
_MEMORY_SCHEME = "memory://"
_INTERPOLATION = re.compile(r"(\\*)\$\{")


def escape_config_literals(value: object) -> object:
    """Escape interpolations and preceding backslashes recursively for literal OmegaConf replay."""
    if isinstance(value, str):
        return _INTERPOLATION.sub(lambda match: match.group(1) * 2 + "\\${", value)
    if isinstance(value, dict):
        return {key: escape_config_literals(item) for key, item in value.items()}
    if isinstance(value, list):
        return [escape_config_literals(item) for item in value]
    return value


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def local_source(path: str | Path) -> str:
    """Return a local store path as an absolute path now; URIs keep their scheme unchanged."""
    text = os.fspath(path) if isinstance(path, str | os.PathLike) else None
    if not isinstance(text, str) or not text:
        _fail(TypeError, f"A dataset store path must be a non-empty str or Path, got {path!r}.")
    return text if is_remote(text) else os.path.abspath(os.path.expanduser(text))


def is_persistent(store_path: str) -> bool:
    """Whether a store outlives this process; ``memory://`` stores (``Data.from_arrays``) do not."""
    return not store_path.startswith(_MEMORY_SCHEME)


def check_positions(values: object, count: int, *, axis: AxisName, label: str, within: str, hint: str) -> list[int]:
    """Return unique zero-based positions below *count* as ints, keeping their order.

    *within* names what the positions count, such as ``"this view of 3 sequences"``; *hint*
    finishes the type errors, naming how to select by ID instead.
    """
    if isinstance(values, str | bytes | Mapping) or not isinstance(values, Sequence | np.ndarray):
        _fail(
            TypeError,
            f"{label}: {axis} are selected by a sequence of zero-based positions within {within}; got "
            f"{type(values).__name__}. {hint}",
        )
    requested = list(values)
    non_integers = [value for value in requested if isinstance(value, bool) or not isinstance(value, int | np.integer)]
    if non_integers:
        _fail(
            TypeError,
            f"{label}: {axis} positions must be integers; got {type(non_integers[0]).__name__} "
            f"{non_integers[0]!r}. {hint}",
        )
    as_ints = [int(value) for value in requested]
    out_of_range = [value for value in as_ints if not 0 <= value < count]
    if out_of_range:
        _fail(
            IndexError, f"{label}: {axis} positions are zero-based within {within}; out of range: {out_of_range[:5]}."
        )
    duplicates = nsmallest(5, (value for value, seen in Counter(as_ints).items() if seen > 1))
    if duplicates:
        _fail(ValueError, f"{label}: each {axis} position may be requested once; duplicated: {duplicates}.")
    return as_ints


def stored_rows(info: SpeciesInfo, axis: AxisName) -> int:
    """Stored rows of *axis* for one species, from metadata."""
    return info.n_tracks_data if axis == "tracks" else info.n_samples


@dataclass(frozen=True)
class SplitChoice:
    """A declared way to partition a species' sequences, carried by a view without reading rows.

    Attributes:
        method: ``"annotation"`` (a sequences column with role ``split``) or ``"chromosome"``.
        column: The split column for ``"annotation"``; ``None`` for ``"chromosome"``.
        chromosomes: For ``"chromosome"``, the explicit ``(key, value)`` pairs among
            ``train_chroms``/``val_chroms``/``test_chroms``; each value is a tuple of chromosome
            names or ``"auto"`` (train only). Names are checked against rows by the loader.
    """

    method: str
    column: str | None = None
    chromosomes: tuple[tuple[str, tuple[str, ...] | str], ...] = ()

    def to_config(self) -> dict[str, object]:
        """Return a new ``split_config`` mapping in the loader's vocabulary."""
        if self.method == _ANNOTATION:
            return {"method": _ANNOTATION, "column": self.column}
        return {"method": _CHROMOSOME} | {
            key: value if isinstance(value, str) else list(value) for key, value in self.chromosomes
        }


def annotation_split(info: SpeciesInfo, column: object, *, label: str) -> SplitChoice:
    """Choose sequences column *column*, which must carry role ``split`` on *info*.

    Roles come from variable metadata; a column's name never implies one. ``"chromosome"``
    partitions need explicit chromosome lists, so they are chosen only through ``split_config``.
    """
    if not isinstance(column, str):
        _fail(TypeError, f"{label}: the split is a sequences column name (str), got {column!r}.")
    if column == _CHROMOSOME:
        _fail(
            ValueError,
            f"{label}: a chromosome split needs explicit chromosome lists and is never derived from the "
            "coordinates alone; declare it as split_config={'method': 'chromosome', 'train_chroms': [...], "
            "'val_chroms': [...], 'test_chroms': [...]} in Data(config=...).",
        )
    if column not in info.split_variables:
        role_hint = (
            f" {column!r} is a sequences column without role {ROLE_SPLIT!r}; roles are declared, never inferred "
            "from a column's name."
            if column in info.sequence_variables
            else ""
        )
        _fail(
            ValueError,
            f"{label}: [{info.name}] has no split column {column!r}.{role_hint} Declared split columns: "
            f"{list(info.split_variables)}. Declare one with regrex.data.storage.annotation_access.add_split, or "
            "sequence_roles={column: 'split'} in Data.from_arrays.",
        )
    return SplitChoice(method=_ANNOTATION, column=column)


def _chromosome_split(info: SpeciesInfo, split_config: Mapping[str, object], *, label: str) -> SplitChoice:
    if _CHROMOSOME not in info.split_options:
        _fail(
            ValueError,
            f"{label}: [{info.name}] split_config.method 'chromosome' needs a sequences annotation with "
            f"coordinates; split options: {list(info.split_options)}.",
        )
    present = [key for key in _CHROMOSOME_KEYS if key in split_config]
    if not present:
        _fail(ValueError, f"{label}: split_config.method 'chromosome' needs explicit {list(_CHROMOSOME_KEYS)}.")
    chromosomes: list[tuple[str, tuple[str, ...] | str]] = []
    for key in present:
        value = split_config[key]
        if value == _AUTO and key == "train_chroms":
            chromosomes.append((key, _AUTO))
            continue
        if not isinstance(value, list | tuple) or not all(isinstance(name, str) for name in value):
            allowed = "a list of chromosome names or 'auto'" if key == "train_chroms" else "a list of chromosome names"
            _fail(TypeError, f"{label}: split_config.{key} must be {allowed}, got {value!r}.")
        if len(set(value)) != len(value):
            _fail(ValueError, f"{label}: split_config.{key} repeats a chromosome: {list(value)}.")
        chromosomes.append((key, tuple(value)))
    return SplitChoice(method=_CHROMOSOME, chromosomes=tuple(chromosomes))


def configured_split(info: SpeciesInfo, split_config: object, *, label: str) -> SplitChoice:
    """Validate a ``split_config`` mapping for *info* against its declared metadata."""
    if not isinstance(split_config, Mapping):
        _fail(TypeError, f"{label}: split_config must be a mapping with a 'method', got {split_config!r}.")
    method = split_config.get("method")
    allowed = {_ANNOTATION: {"method", "column"}, _CHROMOSOME: {"method", *_CHROMOSOME_KEYS}}
    if not isinstance(method, str) or method not in allowed:
        _fail(ValueError, f"{label}: split_config.method must be 'annotation' or 'chromosome', got {method!r}.")
    unknown = sorted(set(split_config) - allowed[method])
    if unknown:
        _fail(
            ValueError,
            f"{label}: split_config with method {method!r} accepts {sorted(allowed[method])}; got {unknown}. "
            "Row filters and loading settings belong to the operation, not the Data view.",
        )
    if method == _CHROMOSOME:
        return _chromosome_split(info, split_config, label=label)
    if "column" not in split_config:
        _fail(ValueError, f"{label}: split_config.method 'annotation' needs an explicit 'column'.")
    return annotation_split(info, split_config["column"], label=label)


def selection_for_species(selection: object, species: Sequence[str], *, label: str) -> Mapping[str, object]:
    """Validate the selected species before routing a per-species selection to loaders."""
    if selection is None:
        return {}
    if not isinstance(selection, Mapping):
        _fail(TypeError, f"{label}: selection must be a mapping recorded by Data.config, got {selection!r}.")
    if selection.get("species") not in species:
        _fail(ValueError, f"{label}: selection species {selection.get('species')!r} does not match {list(species)}.")
    return {str(selection["species"]): selection}


def selected_positions(
    store_path: str,
    species: str,
    selection: object,
    *,
    n_tracks: int,
    n_sequences: int,
    label: str,
    require_nonempty: bool = False,
) -> dict[AxisName, npt.NDArray[np.intp]]:
    """Validate a recorded ``selection`` against its source and return read-only stored positions."""
    if not isinstance(selection, Mapping):
        _fail(TypeError, f"{label}: selection must be a mapping recorded by Data.config, got {selection!r}.")
    unknown = sorted(set(selection) - {"zarr_root", "species", *_AXES})
    if unknown:
        _fail(ValueError, f"{label}: selection accepts zarr_root, species, tracks and sequences; got {unknown}.")
    source_root = selection.get("zarr_root")
    if not isinstance(source_root, str) or local_source(source_root) != store_path:
        _fail(
            ValueError,
            f"{label}: selection positions belong to store {source_root!r}, not {store_path!r}; positions are "
            "never applied to another store. Select rows of this store with Data.select or Data.isel.",
        )
    if selection.get("species") != species:
        _fail(
            ValueError,
            f"{label}: selection positions belong to species {selection.get('species')!r}, not {species!r}; "
            "positions are never applied to another species.",
        )
    positions: dict[AxisName, npt.NDArray[np.intp]] = {}
    counts = {"tracks": n_tracks, "sequences": n_sequences}
    for axis in _AXES:
        count = counts[axis]
        if axis not in selection:
            continue
        if selection[axis] is None:
            _fail(TypeError, f"{label}: selection.{axis} cannot be null; omit it to select all {axis}.")
        rows = check_positions(
            selection[axis],
            count,
            axis=axis,
            label=f"{label} selection",
            within=f"the {count} stored {axis} of {species}",
            hint="Recorded selections hold stored row positions; use Data.select for names.",
        )
        if require_nonempty and not rows:
            _fail(ValueError, f"{label}: selection.{axis} must not be empty for training.")
        array = np.array(rows, dtype=np.intp)
        array.flags.writeable = False
        positions[axis] = array
    return positions


def resolve_view(
    dataset: RegRexDataset, settings: Mapping[str, Any], *, label: str
) -> tuple[tuple[SpeciesInfo, ...], dict[AxisName, npt.NDArray[np.intp]], SplitChoice | None]:
    """Return the species, stored positions and split that *settings* select in *dataset*.

    *settings* holds ``mode`` and ``species`` with their types already checked, plus optional
    ``split_config`` (``None`` for no split) and ``selection``. Only metadata is read.
    """
    names = [settings["species"]] if settings["mode"] == SINGLE_SPECIES else list(settings["species"])
    by_name = {info.name: info for info in dataset.species}
    missing = [name for name in names if name not in by_name]
    if missing:
        _fail(
            KeyError,
            f"{label}: species {missing} not in store {dataset.store_path!r}; available species: {list(by_name)}.",
        )
    infos = tuple(by_name[name] for name in names)
    split_config = settings.get("split_config")
    selection = settings.get("selection")
    if len(infos) != 1 and (split_config is not None or selection is not None):
        _fail(
            ValueError,
            f"{label}: split_config and selection are per-species; use mode 'single-species' with one species.",
        )
    split = configured_split(infos[0], split_config, label=label) if split_config is not None else None
    positions = (
        selected_positions(
            dataset.store_path,
            infos[0].name,
            selection,
            n_tracks=infos[0].n_tracks_data,
            n_sequences=infos[0].n_samples,
            label=label,
        )
        if selection is not None
        else {}
    )
    return infos, positions, split


def view_config(
    store_path: str,
    species: Sequence[str],
    positions: Mapping[AxisName, npt.NDArray[np.intp]],
    split: SplitChoice | None,
    *,
    label: str,
) -> dict[str, object]:
    """Return a new replayable ``data`` group mapping for a view of a persistent store.

    Strings are escaped for literal OmegaConf resolution when saved as YAML.

    Raises:
        ValueError: The store is held in memory, so no path can replay it.
    """
    if not is_persistent(store_path):
        _fail(
            ValueError,
            f"{label} is replayable only for a persistent store, but this Data is held in memory "
            "(Data.from_arrays). Write the arrays to a stored dataset and open it with Data(path).",
        )
    config: dict[str, object] = {"zarr_root": store_path}
    if len(species) == 1:
        config |= {"mode": SINGLE_SPECIES, "species": species[0]}
    else:
        config |= {"mode": MULTI_SPECIES, "species": list(species)}
    if split is not None:
        config["split_config"] = split.to_config()
    if positions:
        config["selection"] = {"zarr_root": store_path, "species": species[0]} | {
            axis: positions[axis].tolist() for axis in _AXES if axis in positions
        }
    return {key: escape_config_literals(value) for key, value in config.items()}
