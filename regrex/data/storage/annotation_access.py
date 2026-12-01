"""Public operations that add or update annotations of a RegRex dataset.

Each operation validates its input against the schema (`regrex.data.storage.annotations`) and ends in
the publication path, [`regrex.data.storage.annotation_storage.publish()`][regrex.data.storage.annotation_storage.publish] (or
[`publish_many()`][regrex.data.storage.annotation_storage.publish_many] for several annotations at once), which writes a new
generation, verifies it and switches the inventory to it. Read annotations with
[`regrex.data.storage.annotation_storage.resolve()`][regrex.data.storage.annotation_storage.resolve].
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, NoReturn, cast

import numpy as np
import pandas as pd
import xarray as xr
import zarr

from regrex.data.storage import annotations as ann
from regrex.data.storage.annotation_storage import annotation_label, publish, publish_many, resolve
from regrex.data.storage.annotations import (
    ROLE_SPLIT,
    AnnotationAxis,
    AnnotationVariable,
    AxisName,
    InvalidAnnotationError,
    MissingAnnotationError,
    Role,
    VariableInfo,
)
from regrex.data.storage.dataset_store import AnnotationEntry, open_store, read_inventory, species_group
from regrex.data.storage.sequence_integrity import SEQUENCE_HASH_VARIABLE, DuplicateSequencePolicy
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def publish_frame(
    store_path: str | Path,
    species: str,
    axis: AxisName,
    frame: pd.DataFrame,
    *,
    description: str,
    variables: Mapping[str, str | VariableInfo] | None = None,
    produced_by: str,
    provenance: Mapping[str, Any] | None = None,
    relabel_tracks: bool = False,
    duplicate_sequence_policy: DuplicateSequencePolicy | None = None,
) -> AnnotationEntry:
    """`publish()` a DataFrame holding the axis ID column (`id` or `track_id`).

    Args:
        store_path: Dataset store.
        species: Species group.
        axis: Annotation axis.
        frame: One row per axis entry.
        description: One line describing the annotation.
        variables: Per column, its description or a `VariableInfo` (for a role or attrs).
            Coordinates may be omitted; they get canonical descriptions.
        produced_by: Component writing it.
        provenance: JSON mapping describing how it was produced.
        relabel_tracks: Allow replacing registered tracks with a different `track_id` order;
            only for a `target` rewritten to that order (see
            [`publish_many()`][regrex.data.storage.annotation_storage.publish_many]).
        duplicate_sequence_policy: For sequences, persist `auto` (the default), `allow`, or
            `reject` duplicate handling. `auto` allows identical short sequences at genomic
            loci with distinct coordinate tuples and rejects coordinate-free duplicates.

    Example:
        >>> publish_frame(store, "human", "sequences", frame, description="ATAC peaks, hg38",
        ...               variables={"split": split_info("Chromosome holdout"), "gc": "GC fraction"},
        ...               produced_by="notebook")  # doctest: +SKIP
    """
    schema = ann.get_axis(axis)
    if axis == "sequences" and SEQUENCE_HASH_VARIABLE in frame.columns:
        _fail(
            InvalidAnnotationError,
            f"{annotation_label(species, axis)}: {SEQUENCE_HASH_VARIABLE!r} is derived from stored seq and cannot "
            "be supplied. Remove it; publication generates the hashes centrally.",
        )
    ds = ann.from_frame(
        frame, schema, label=annotation_label(species, axis), description=description, variables=variables
    )
    return publish(
        store_path,
        species,
        axis,
        ds,
        produced_by=produced_by,
        provenance=provenance,
        relabel_tracks=relabel_tracks,
        duplicate_sequence_policy=duplicate_sequence_policy,
    )


def set_annotation_variables(
    store_path: str | Path,
    species: str,
    axis: AxisName,
    variables: Mapping[str, AnnotationVariable],
    *,
    produced_by: str,
    overwrite: bool = False,
    annotation_description: str | None = None,
) -> AnnotationEntry:
    """Add (or, with `overwrite`, replace) variables of an annotation in one publication.

    All other variables, their attrs and the annotation's provenance are kept. A replaced
    variable's attrs are replaced too, so metadata describing the old values does not survive.
    `produced_by` is recorded on every written variable. A species without a sequence annotation
    gets one, indexed by `<species>/id` and described by `annotation_description`.

    Raises:
        InvalidAnnotationError: A variable already exists and `overwrite` is False, or values
            or metadata violate the schema.
        MissingAnnotationError: The annotation does not exist and cannot be created (tracks, or
            no `annotation_description`).
    """
    updated = _with_variables(
        store_path,
        species,
        axis,
        variables,
        produced_by=produced_by,
        overwrite=overwrite,
        annotation_description=annotation_description,
    )
    return publish(store_path, species, axis, updated, produced_by=produced_by)


def set_annotation_variables_many(
    store_path: str | Path,
    updates: Mapping[tuple[str, AxisName], Mapping[str, AnnotationVariable]],
    *,
    produced_by: str,
    overwrite: bool = False,
    annotation_description: str | None = None,
) -> dict[tuple[str, AxisName], AnnotationEntry]:
    """Apply `set_annotation_variables()` to several annotations in one publication.

    Every update is prepared and validated before anything is written, and the inventory is
    switched once ([`publish_many()`][regrex.data.storage.annotation_storage.publish_many]): either every annotation gets
    its new variables or none does.

    Raises:
        InvalidAnnotationError: As `set_annotation_variables()`, for any update.
        MissingAnnotationError: As `set_annotation_variables()`, for any update.
    """
    candidates = {
        (species, axis): _with_variables(
            store_path,
            species,
            axis,
            variables,
            produced_by=produced_by,
            overwrite=overwrite,
            annotation_description=annotation_description,
        )
        for (species, axis), variables in updates.items()
    }
    return publish_many(store_path, candidates, produced_by=produced_by)


def _with_variables(
    store_path: str | Path,
    species: str,
    axis: AxisName,
    variables: Mapping[str, AnnotationVariable],
    *,
    produced_by: str,
    overwrite: bool,
    annotation_description: str | None,
) -> xr.Dataset:
    """The annotation with `variables` added or replaced, not yet published."""
    schema = ann.get_axis(axis)
    label = annotation_label(species, axis)
    ds = _existing_or_new(store_path, species, schema, annotation_description, label=label)
    if schema.name == "sequences" and SEQUENCE_HASH_VARIABLE in variables:
        _fail(
            InvalidAnnotationError,
            f"{label}: {SEQUENCE_HASH_VARIABLE!r} is derived from stored seq and cannot be added or overwritten.",
        )
    ann.check_not_reserved(list(variables), schema, label=label)
    existing = sorted(set(variables) & {str(n) for n in ds.data_vars})
    if existing and not overwrite:
        _fail(
            InvalidAnnotationError,
            f"{label} already has variable(s) {existing}; pass overwrite=True to replace them, or use new names.",
        )
    normalized = {}
    for name, var in variables.items():
        variable_label = f"{label} {name!r}"
        values = _align_series(var.values, ds, schema, label=variable_label)
        normalized[name] = (
            schema.dim,
            ann.normalize_values(variable_label, values, kind=schema.coordinates.get(name)),
            {
                **var.info().to_attrs(),
                "produced_by": produced_by,
            },
        )
    return ds.assign(normalized)


def _align_series(values: Any, ds: xr.Dataset, schema: AnnotationAxis, *, label: str) -> Any:
    """Align an explicitly indexed Series to the annotation IDs.

    A default `RangeIndex` retains the documented positional behavior. Any other index is
    treated as an ID-bearing contract so reordered values cannot silently attach to wrong rows.
    """
    if not isinstance(values, pd.Series):
        return values
    index = values.index
    positional = isinstance(index, pd.RangeIndex) and index.equals(pd.RangeIndex(len(values)))
    if positional:
        return values
    if not index.is_unique:
        duplicates = index[index.duplicated()].unique().tolist()
        _fail(InvalidAnnotationError, f"{label}: Series index has duplicate ID label(s) {duplicates[:5]}.")

    expected = pd.Index(np.asarray(ds[schema.dim].values, dtype=object), name=index.name)
    missing = expected.difference(index, sort=False).tolist()
    extra = index.difference(expected, sort=False).tolist()
    if missing or extra:
        _fail(
            InvalidAnnotationError,
            f"{label}: Series index must exactly match the {schema.id_name!r} values; "
            f"missing label(s) {missing[:5]}, extra label(s) {extra[:5]}.",
        )
    return values.reindex(expected)


def _existing_or_new(
    store_path: str | Path, species: str, schema: AnnotationAxis, description: str | None, *, label: str
) -> xr.Dataset:
    """The registered annotation, or a new, empty sequence annotation indexed by `<species>/id`."""
    root = open_store(store_path)
    entry = read_inventory(root).entry_for(species, schema.name)
    if entry is not None:
        return resolve(store_path, species, schema.name, root=root).dataset()
    if schema.name != "sequences":
        _fail(MissingAnnotationError, f"{label} is not registered; publish it with publish_frame (it needs track_id).")
    if description is None:
        _fail(
            MissingAnnotationError,
            f"{label} does not exist yet; pass annotation_description=... to create it from '{species}/id'.",
        )
    ids = np.asarray(cast(zarr.Array, species_group(root, species)["id"])[:], dtype=object)
    return xr.Dataset(coords={schema.dim: ids}, attrs={ann.DESCRIPTION_ATTR: description})


INTERACTIVE_PRODUCER = "interactive"
"""Default ``produced_by`` for single-variable writes from notebooks and scripts."""


def add_annotation_variable(
    store_path: str | Path,
    species: str,
    axis: AxisName,
    name: str,
    values: Any,
    *,
    description: str,
    role: Role | None = None,
    overwrite: bool = False,
    produced_by: str = INTERACTIVE_PRODUCER,
    annotation_description: str | None = None,
    **attrs: Any,
) -> AnnotationEntry:
    """Add one variable to an annotation (see `set_annotation_variables()`).

    Extra keyword arguments are stored as the variable's attrs.

    Example:
        >>> add_annotation_variable(store, "human", "sequences", "gc", gc, description="GC fraction")  # doctest: +SKIP
    """
    variable = AnnotationVariable(values, description, role=role, attrs=attrs)
    return set_annotation_variables(
        store_path,
        species,
        axis,
        {name: variable},
        produced_by=produced_by,
        overwrite=overwrite,
        annotation_description=annotation_description,
    )


def add_split(
    store_path: str | Path,
    species: str,
    name: str,
    values: Any,
    *,
    description: str,
    overwrite: bool = False,
    produced_by: str = INTERACTIVE_PRODUCER,
    annotation_description: str | None = None,
    **attrs: Any,
) -> AnnotationEntry:
    """Add a split scheme (role `split`) to a species' sequence annotation.

    Values must be `train`, `val`, `test` or `unassigned`. Select the scheme for training
    with `split_config: {method: annotation, column: <name>}`.

    Example:
        >>> add_split(store, "human", "fold_0", folds, description="Orthology split, seed 0")  # doctest: +SKIP
    """
    return add_annotation_variable(
        store_path,
        species,
        "sequences",
        name,
        values,
        description=description,
        role=ROLE_SPLIT,
        overwrite=overwrite,
        produced_by=produced_by,
        annotation_description=annotation_description,
        **attrs,
    )
