"""Canonical stored-sequence hashes, bounded scans and duplicate policies."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from typing import Literal, cast

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from tqdm.auto import tqdm

from regrex.data.storage import annotations as ann
from regrex.data.storage import dataset_store as store
from regrex.data.storage.annotations import InvalidAnnotationError

SEQUENCE_HASH_VARIABLE = "seq_sha256"
"""Per-row SHA-256 of the canonical serialization of the stored ``seq`` row."""

DUPLICATE_SEQUENCE_POLICY_ATTR = ann.DUPLICATE_SEQUENCE_POLICY_ATTR
"""Sequence-annotation attr controlling duplicate stored-sequence handling."""

DuplicateSequencePolicy = Literal["auto", "allow", "reject"]
_DUPLICATE_SEQUENCE_POLICIES = frozenset({"auto", "allow", "reject"})
_SEQUENCE_HASH_TAG = b"regrex-sequence-sha256-v1\0"
SEQUENCE_HASH_BATCH_BYTES = 64 * 1024 * 1024
"""Budget for decoded/canonical sequence buffers and hash output (at least one row)."""


def _stored_sequence_hashes(group: zarr.Group, *, label: str) -> np.ndarray:
    """Materialize per-row hashes for publication; verification consumes batches instead."""
    sequence = cast(zarr.Array, group["seq"])
    hashes = np.empty(int(sequence.shape[0]), dtype="<U64")
    for start, batch in _iter_stored_sequence_hashes(group, label=label):
        hashes[start : start + len(batch)] = batch
    return hashes


def _iter_stored_sequence_hashes(group: zarr.Group, *, label: str) -> Iterator[tuple[int, np.ndarray]]:
    """Yield row offsets and deterministic SHA-256 hashes in bounded batches.

    The serialization is a version tag, little-endian NumPy dtype string, row shape, and
    C-contiguous little-endian row bytes. The budget includes both decoded and canonical
    sequence buffers plus hash output, with a minimum of one row. Zarr may decode larger
    physical chunks internally; retained caller outputs are outside this batch budget.
    """
    sequence = cast(zarr.Array, group["seq"])
    n_rows = int(sequence.shape[0])
    row_shape = tuple(int(size) for size in sequence.shape[1:])
    dtype = np.dtype(sequence.dtype).newbyteorder("<")
    header = _SEQUENCE_HASH_TAG + f"{dtype.str}\0{','.join(map(str, row_shape))}\0".encode()
    row_bytes = max(1, int(np.prod(row_shape, dtype=np.int64)) * dtype.itemsize)
    # A dtype/endian or layout conversion may coexist with the decoded read. Do not
    # cap logical reads at storage chunks: small chunks otherwise cause tiny requests.
    bytes_per_row = 2 * row_bytes + np.dtype("<U64").itemsize
    batch_rows = max(1, SEQUENCE_HASH_BATCH_BYTES // bytes_per_row)
    with tqdm(total=n_rows, desc=f"Hashing DNA: {label}", unit="row", disable=None) as progress:
        for start in range(0, n_rows, batch_rows):
            stop = min(start + batch_rows, n_rows)
            values = np.ascontiguousarray(sequence[start:stop], dtype=dtype)
            hashes = np.empty(stop - start, dtype="<U64")
            for index, row in enumerate(values):
                hasher = hashlib.sha256(header)
                hasher.update(row)
                hashes[index] = hasher.hexdigest()
            # Do not keep the previous decoded batch (including its last row view)
            # alive while allocating the next read or while the caller consumes hashes.
            del row, values
            progress.update(stop - start)
            yield start, hashes
            del hashes


def _duplicate_sequence_policy(ds: xr.Dataset, *, label: str, required: bool) -> DuplicateSequencePolicy:
    """Read and validate a sequence annotation's persisted duplicate policy."""
    policy = ds.attrs.get(DUPLICATE_SEQUENCE_POLICY_ATTR)
    if policy is None and not required:
        return "auto"
    if not isinstance(policy, str) or policy not in _DUPLICATE_SEQUENCE_POLICIES:
        suffix = (
            " Republish the sequences annotation through publish_frame() to add hashes and a policy."
            if required and policy is None
            else ""
        )
        store._fail(
            InvalidAnnotationError,
            f"{label}: {DUPLICATE_SEQUENCE_POLICY_ATTR!r} must be one of "
            f"{sorted(_DUPLICATE_SEQUENCE_POLICIES)}; got {policy!r}.{suffix}",
        )
    return cast(DuplicateSequencePolicy, policy)


def _verify_sequence_integrity(
    ds: xr.Dataset,
    group: zarr.Group,
    *,
    label: str,
    required: bool,
    expected_hashes: np.ndarray | None = None,
) -> None:
    """Verify generated hashes and apply the coordinate-aware duplicate policy."""
    if SEQUENCE_HASH_VARIABLE not in ds.data_vars:
        if required:
            store._fail(
                InvalidAnnotationError,
                f"{label}: missing required {SEQUENCE_HASH_VARIABLE!r}. Republish the sequences annotation "
                "from its original source with publish_frame() so RegRex can derive hashes from stored seq.",
            )
        return
    hashes = np.asarray(ds[SEQUENCE_HASH_VARIABLE].values, dtype=object)
    if expected_hashes is None:
        batches = _iter_stored_sequence_hashes(group, label=label)
    else:
        batch_rows = max(1, SEQUENCE_HASH_BATCH_BYTES // expected_hashes.dtype.itemsize)
        batches = (
            (start, expected_hashes[start : start + batch_rows]) for start in range(0, len(expected_hashes), batch_rows)
        )
    mismatch_count = 0
    first_mismatch = None
    for start, expected in batches:
        mismatches = np.flatnonzero(hashes[start : start + len(expected)] != expected)
        if mismatches.size and first_mismatch is None:
            first_mismatch = start + int(mismatches[0])
        mismatch_count += int(mismatches.size)
    if first_mismatch is not None:
        identifier = str(ds[ann.SEQUENCES.dim].values[first_mismatch])
        store._fail(
            InvalidAnnotationError,
            f"{label}: {SEQUENCE_HASH_VARIABLE!r} does not match stored seq at row {first_mismatch} "
            f"(id {identifier!r}; {mismatch_count} mismatch(es)). Republish the annotation after changing seq.",
        )
    policy = _duplicate_sequence_policy(ds, label=label, required=required)
    if policy == "allow":
        return
    ids = np.asarray(ds[ann.SEQUENCES.dim].values, dtype=object)
    coordinates = ann.SEQUENCES.coordinates
    if policy == "reject" or not all(name in ds.data_vars for name in coordinates):
        repeated = pd.Index(hashes).duplicated(keep=False)
        if not repeated.any():
            return
        first = int(np.argmax(repeated))
        conflicts = [str(identifier) for identifier in ids[hashes == hashes[first]]]
        if policy == "reject":
            store._fail(
                InvalidAnnotationError,
                f"{label}: duplicate stored sequence for IDs {conflicts!r} under policy='reject'. "
                "Use duplicate_sequence_policy='auto' for distinct genomic loci, or 'allow' for intentional duplicates.",
            )
        store._fail(
            InvalidAnnotationError,
            f"{label}: duplicate stored sequence for IDs {conflicts!r} under policy='auto' without complete "
            "genomic coordinates. Use duplicate_sequence_policy='allow' for intentional non-genomic replicates.",
        )
    chromosome, starts, ends = (ds[name].values for name in ("chromosome", "start", "end"))
    hash_order, _ = pd.factorize(hashes, sort=False)
    locations = pd.DataFrame({"hash": hash_order, "chromosome": chromosome, "start": starts, "end": ends}, copy=False)
    repeated_rows = np.flatnonzero(locations.duplicated(keep=False).to_numpy())
    if repeated_rows.size:
        # Keep the original diagnostic order: first digest, then first conflicting locus.
        first = int(repeated_rows[np.argmin(hash_order[repeated_rows])])
        matching = hash_order == hash_order[first]
        for values in (chromosome, starts, ends):
            matching &= values == values[first]
        conflict_ids = [str(identifier) for identifier in ids[matching]]
        location = (str(chromosome[first]), int(starts[first]), int(ends[first]))
        store._fail(
            InvalidAnnotationError,
            f"{label}: duplicate stored sequence for IDs {conflict_ids!r} at the same genomic coordinate "
            f"{location!r} under policy='auto'. Use duplicate_sequence_policy='allow' only for intentional duplicates.",
        )


def check_sequence_integrity(ds: xr.Dataset, group: zarr.Group, *, label: str) -> xr.Dataset:
    """Return a validated sequence annotation after a read-only integrity check.

    Hashes are derived from the stored ``seq`` array, the default duplicate policy is persisted in
    memory, and the same duplicate rules used during registered reads are applied. The store is not
    modified.
    """
    attrs = dict(ds.attrs)
    _duplicate_sequence_policy(ds, label=label, required=False)
    attrs.setdefault(DUPLICATE_SEQUENCE_POLICY_ATTR, "auto")
    hashes = _stored_sequence_hashes(group, label=label)
    prepared = ds.assign(
        {
            SEQUENCE_HASH_VARIABLE: (
                ann.SEQUENCES.dim,
                hashes,
                {ann.DESCRIPTION_ATTR: "SHA-256 of the canonical serialization of the stored sequence row."},
            )
        }
    ).assign_attrs(attrs)
    prepared = ann.validate(prepared, ann.SEQUENCES, label=label)
    _verify_sequence_integrity(prepared, group, label=label, required=True, expected_hashes=hashes)
    return prepared
