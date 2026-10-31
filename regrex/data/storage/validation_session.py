"""Setup-scoped annotation reuse; annotation_storage remains the authoritative validator."""

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import zarr

from regrex.data.storage import annotation_storage
from regrex.data.storage import annotations as ann
from regrex.data.storage import dataset_store as store
from regrex.data.storage.annotations import AxisName, InvalidAnnotationError, MissingAnnotationError
from regrex.data.storage.validation import VALIDATION_ATTR


@dataclass(frozen=True)
class ValidationReport:
    """Work and outcomes for one setup operation, not a reusable integrity certificate.

    ``statuses`` records executed full checks; ``reused_annotations`` records entries
    covered by an accepted proof instead. Neither includes presence-only reads.
    ``completed`` means setup succeeded, not that this process performed full checks.
    """

    store_path: str
    statuses: tuple[annotation_storage.AnnotationStatus, ...]
    cache_hits: int
    elapsed_seconds: float
    completed: bool
    validation_source: str = "fresh"
    reused_annotations: tuple[store.AnnotationEntry, ...] = ()


class ValidationSession:
    """Share verified annotations within one setup, with exclusive read access assumed.

    Fresh handles detect inventory and array-metadata changes; they cannot detect arbitrary
    in-place chunk writes. Concurrent writers are unsupported. Never retain this session
    for another setup or send it to workers; datasets retain only resolved references.
    """

    def __init__(self, store_path: str, species: Sequence[str]) -> None:
        self.store_path = store_path
        self.root = store.open_store(store_path)
        self.inventory = store.read_inventory(self.root)
        self._species = tuple(species)
        self._entries: dict[str, list[store.AnnotationEntry]] = {name: [] for name in species}
        for entry in self.inventory.entries:
            if entry.species in self._entries:
                self._entries[entry.species].append(entry)
        self._metadata = self._snapshot(self.root)
        self._refs: dict[tuple[str, AxisName, bool], annotation_storage.AnnotationRef] = {}
        self._statuses: list[annotation_storage.AnnotationStatus] = []
        self._cache_hits = 0
        self._started = perf_counter()
        self._elapsed: float | None = None
        self._active = True
        self._completed = False
        self._integrity_verified = False
        self._reused_annotations: list[store.AnnotationEntry] = []
        self.validation_source = "fresh"
        self._version = self.root.attrs.get(VALIDATION_ATTR)

    def _snapshot(self, root: zarr.Group) -> dict[str, object]:
        return {name: self._snapshot_species(root, name) for name in self._entries}

    @staticmethod
    def _snapshot_species(root: zarr.Group, name: str) -> dict[str, object]:
        group = store.species_group(root, name)
        return {
            "attrs": dict(group.attrs),
            "arrays": {key: array.metadata.to_dict() for key, array in group.arrays()},
        }

    def assert_current(self, species: str | None = None) -> None:
        """Check one species during construction, or the entire session at the final boundary."""
        if not self._active:
            store._fail(RuntimeError, "Validation session is closed; start a fresh setup.")
        if species is not None and species not in self._entries:
            store._fail(ValueError, f"Species {species!r} is outside this validation session.")
        try:
            # open_store traverses the whole store's layout. Only do that at session
            # boundaries; local checks refresh root metadata without traversing other species.
            fresh = store.open_store(self.store_path) if species is None else zarr.open_group(self.store_path, mode="r")
            store.require_supported_schema(fresh, self.store_path)
            names = tuple(self._entries) if species is None else (species,)
            if (
                store.read_inventory(fresh) != self.inventory
                or fresh.attrs.get(VALIDATION_ATTR) != self._version
                or any(self._snapshot_species(fresh, name) != self._metadata[name] for name in names)
            ):
                store._fail(
                    InvalidAnnotationError, f"{self.store_path}: dataset changed during setup; retry without writers."
                )
            for name in names:
                for entry in self._entries[name]:
                    annotation_storage.require_present(fresh, entry)
        except Exception:
            self.close()
            raise

    def resolve(self, species: str, axis: AxisName, *, verify: bool = True) -> annotation_storage.AnnotationRef:
        """Resolve with full verification or a current proof covering this session's inventory."""
        self.assert_current(species)
        key = (species, axis, verify)
        if key in self._refs:
            self._cache_hits += 1
            return self._refs[key]
        entry = self.inventory.entry_for(species, axis)
        try:
            reused = verify and self._integrity_verified and entry is not None
            if reused:
                assert entry is not None
                ref = annotation_storage.AnnotationRef(
                    self.root,
                    entry,
                    annotation_storage._read_annotation(
                        self.root.store,
                        entry.path,
                        ann.get_axis(axis),
                        label=annotation_storage.annotation_label(species, axis),
                        schema_verified=True,
                    ),
                )
            else:
                ref = annotation_storage.resolve(
                    self.store_path, species, axis, root=self.root, inventory=self.inventory, verify=verify
                )
        except (MissingAnnotationError, InvalidAnnotationError) as exc:
            if verify and entry is not None:
                state: Literal["missing", "invalid"] = (
                    "missing" if isinstance(exc, MissingAnnotationError) else "invalid"
                )
                self._statuses.append(annotation_storage.AnnotationStatus(entry, state, str(exc)))
            self.close()
            raise
        except Exception:
            self.close()
            raise
        self.assert_current(species)
        if verify:
            if reused:
                self._reused_annotations.append(ref.entry)
            else:
                self._statuses.append(annotation_storage.AnnotationStatus(ref.entry, "ok"))
        self._refs[key] = ref
        return ref

    def finish(self) -> None:
        """Check the final generation boundary before publishing constructed datasets."""
        self.assert_current()
        self._completed = True
        self.close()

    def close(self) -> None:
        """Drop reusable results, including after any setup failure."""
        self._refs.clear()
        self._active = False
        if self._elapsed is None:
            self._elapsed = perf_counter() - self._started

    @property
    def report(self) -> ValidationReport:
        """An immutable summary with no array handles or reusable verification state."""
        return ValidationReport(
            self.store_path,
            tuple(self._statuses),
            self._cache_hits,
            self._elapsed if self._elapsed is not None else perf_counter() - self._started,
            self._completed,
            self.validation_source,
            tuple(self._reused_annotations),
        )
