"""
Multi-mode datasets for single and multi-species Enformer training.
"""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from regrex.data.loading.augmentations import Augmentation, CenterCrop, Cropper, build_augmentations
from regrex.data.storage.annotation_storage import AnnotationRef, resolve
from regrex.data.storage.annotations import ROLE_SPLIT, InvalidAnnotationError, MissingAnnotationError, split_variables
from regrex.data.storage.dataset import resolve_store_path
from regrex.data.storage.dataset_store import AnnotationInventory, open_store, read_inventory
from regrex.data.storage.store_arrays import stored_shift_pad, validate_species_arrays
from regrex.data.storage.target_storage import resolve_target_array
from regrex.data.storage.validation_session import ValidationSession
from regrex.data.targets.target_geometry import resolve_target_coordinates
from regrex.data.targets.target_transforms import ZARR_ATTR_PREFIX, SoftClipParams
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import is_remote, rparent

logger = setup_logger(__name__)


def build_celltype_union_mapping(zarr_root: str | Path, species_list: list[str]) -> dict:
    """Build a union mapping of track (cell type) names across species, from each species'
    tracks annotation (see :mod:`regrex.data.storage.annotations`)."""
    store_path = str(zarr_root)
    root = open_store(store_path)
    inventory = read_inventory(root)

    # Collect cell types per species
    specie_celltypes = {}
    all_celltypes = set()

    for species in species_list:
        if inventory.entry_for(species, "tracks") is None:
            msg = (
                f"[{species}] cannot build a cross-species track union without a registered, "
                "verified tracks annotation."
            )
            logger.error(msg)
            raise MissingAnnotationError(msg)
        tracks_ref = resolve(store_path, species, "tracks", root=root, inventory=inventory)
        celltypes = list(tracks_ref.read()["track_id"])
        specie_celltypes[species] = celltypes
        all_celltypes.update(celltypes)

    # Create union mapping
    celltype_list = sorted(all_celltypes)
    celltype_to_idx = {ct: idx for idx, ct in enumerate(celltype_list)}
    idx_to_celltype = {idx: ct for ct, idx in celltype_to_idx.items()}

    # Create masks (1 if celltype exists for species, 0 otherwise)
    specie_masks = {}
    for species in species_list:
        mask = [1 if ct in specie_celltypes[species] else 0 for ct in celltype_list]
        specie_masks[species] = np.array(mask, dtype=np.float32)

    logger.info(f"Built cell type union: {len(celltype_list)} total cell types")
    for species in species_list:
        n_celltypes = len(specie_celltypes[species])
        logger.info(f"  {species}: {n_celltypes} cell types")

    return {
        "celltype_to_idx": celltype_to_idx,
        "idx_to_celltype": idx_to_celltype,
        "specie_celltypes": specie_celltypes,
        "specie_masks": specie_masks,
        "n_celltypes_total": len(celltype_list),
        "celltype_list": celltype_list,
    }


# this is used to either train the single species baseline
class SingleSpecieDataset(Dataset):
    """
    Single-species dataset with cross-species similarity weights.

    Use for: Training single-species baselines or when you want similarity
    weights for cross-species prediction.

    A registered tracks annotation is required because it is the authoritative source of target
    labels and target-axis order. The sequence annotation is optional; features that depend on
    per-window metadata (such as annotation- or chromosome-based splits and specificity
    filtering) raise a clear ``ValueError`` when it is absent.
    """

    def __init__(
        self,
        zarr_root: str | Path,
        split: str,
        species: str,
        split_config: dict,
        augmentations: Sequence[str | Mapping | Augmentation] | None = None,
        target_array: str = "target",
        verify_annotations: bool = True,
        *,
        _validation: ValidationSession | None = None,
    ):
        """
        Args:
            zarr_root: Dataset directory or the ``*.zarr`` store inside it
            split: 'train', 'val', or 'test'
            species: Species name
            split_config: Split configuration (see _compute_split_indices)
            target_array: Source or published derived target array to load.
            augmentations: Ordered list of augmentations to apply, each either a bare
                name (e.g. ``"reverse_complement"``) or a single-key mapping of name to
                its params (e.g. ``{"stochastic_shift": {"max_shift": 4}}``). See
                `regrex.data.loading.augmentations` for the registry of available augmentations.
                A `StochasticShift` entry, if present, always runs first regardless of
                its position in this list — it determines the crop window (falling back
                to a deterministic center crop when absent) that later augmentations
                such as `ReverseComplement` operate on.
            verify_annotations: Verify registered annotations (full contract: row count,
                digest, ID alignment) once during initialization. The tracks annotation is
                required regardless. With False, registered generations are only checked for
                presence -- no separate or sampled ID checks are performed on top of that.
        """
        # Accept the dataset directory as well as the *.zarr store path directly.
        store_path = resolve_store_path(zarr_root)
        self.zarr_root = store_path if is_remote(store_path) else Path(store_path)
        self.dataset_dir = rparent(store_path)
        self.split = split
        self.species = species
        self.target_array = target_array
        self.verify_annotations = verify_annotations

        # Open the store and its annotation inventory once; both annotations below reuse this
        # single root and inventory.
        if _validation is not None:
            if store_path != _validation.store_path:
                message = "Validation session belongs to another store."
                logger.error(message)
                raise ValueError(message)
            _validation.assert_current(species)
        self.zarr_group = _validation.root if _validation is not None else open_store(str(self.zarr_root))
        self.specie_group = self.zarr_group[species]
        self.inventory: AnnotationInventory = (
            _validation.inventory if _validation is not None else read_inventory(self.zarr_group)
        )

        # The core arrays always obey the same metadata-only contract.
        # ``verify_annotations=False`` skips annotation digest/alignment work only.
        seq_len, _output_bins, _n_tracks = validate_species_arrays(self.specie_group, label=f"[{species}]")

        # Resolve the optional sequences annotation only when it is registered; its absence is
        # valid by design (see the module docstring in `regrex.data.storage.annotations`).
        self._sequences_ref: AnnotationRef | None = None
        if self.inventory.entry_for(species, "sequences") is not None:
            self._sequences_ref = (
                _validation.resolve(species, "sequences", verify=verify_annotations)
                if _validation is not None
                else resolve(
                    store_path,
                    species,
                    "sequences",
                    root=self.zarr_group,
                    inventory=self.inventory,
                    verify=verify_annotations,
                )
            )
        # Read once (when present) and reuse for splitting, padding columns and the
        # specificity filter. Absent: an empty frame with no columns to look up.
        self._sequences: pd.DataFrame = (
            self._sequences_ref.read()
            if self._sequences_ref is not None
            else pd.DataFrame(index=pd.RangeIndex(seq_len))
        )

        if self.inventory.entry_for(species, "tracks") is None:
            msg = (
                f"[{species}] requires a registered tracks annotation to label the target axis. "
                "Publish it with publish_frame(..., axis='tracks', "
                "frame=pd.DataFrame({'track_id': [...] }), ...) before loading the dataset."
            )
            logger.error(msg)
            raise MissingAnnotationError(msg)
        self._tracks_ref: AnnotationRef = (
            _validation.resolve(species, "tracks", verify=verify_annotations)
            if _validation is not None
            else resolve(
                store_path, species, "tracks", root=self.zarr_group, inventory=self.inventory, verify=verify_annotations
            )
        )
        self.celltype_names = list(self._tracks_ref.read()["track_id"])

        # Compute split indices based on configuration
        self.indices = self._compute_split_indices(split_config)

        # Optional per-sequence specificity filter (applied on top of the base split).
        self._apply_specificity_filter(split_config)

        # Get arrays. The required tracks annotation is the authoritative target-label source.
        self.sequences = self.specie_group["seq"]
        self.targets = resolve_target_array(self.specie_group, target_array, track_names=self.celltype_names)

        # shift_pad is the flank (bases) stored on each side of the model-input window.
        self.shift_pad = stored_shift_pad(self.sequences, label=f"[{species}]")
        self.input_length = self.sequences.shape[1] - 2 * self.shift_pad
        self.target_coordinates = resolve_target_coordinates(
            dict(self.specie_group["target"].attrs),
            dict(self.targets.attrs),
            input_length=self.input_length,
            stored_bins=self.targets.shape[1],
            label=f"[{species}]",
        )

        # Load per-window padding from the (already loaded) sequence annotation so
        # __getitem__ can produce a geometric content_mask (and target_mask) without
        # reading the full sequence array.
        # (N, 6) int32: [left_pad, right_pad, n_left_inv, n_right_inv, wide_left_pad, wide_right_pad]
        self._padding: np.ndarray | None = None
        self._has_target_invalidity = False
        sequences = self._sequences
        padding_columns = {"left_pad", "right_pad"}
        present_padding = padding_columns & set(sequences.columns)
        if present_padding and present_padding != padding_columns:
            missing = sorted(padding_columns - present_padding)
            msg = f"[{species}] sequence annotation has incomplete padding metadata; missing {missing}."
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        stored_padding_columns = {"wide_left_pad", "wide_right_pad"}
        present_stored_padding = stored_padding_columns & set(sequences.columns)
        if present_stored_padding and present_stored_padding != stored_padding_columns:
            missing = sorted(stored_padding_columns - present_stored_padding)
            msg = f"[{species}] sequence annotation has incomplete stored-window padding metadata; missing {missing}."
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        if present_stored_padding and not present_padding:
            msg = (
                f"[{species}] stored-window padding ('wide_left_pad'/'wide_right_pad') requires "
                "'left_pad'/'right_pad' for the central model-input window."
            )
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        target_invalidity_columns = {"tgt_n_left_invalid", "tgt_n_right_invalid"}
        present_target_invalidity = target_invalidity_columns & set(sequences.columns)
        if present_target_invalidity and present_target_invalidity != target_invalidity_columns:
            missing = sorted(target_invalidity_columns - present_target_invalidity)
            msg = f"[{species}] sequence annotation has incomplete target-invalidity metadata; missing {missing}."
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        validated_target_invalidity: tuple[np.ndarray, np.ndarray] | None = None
        if target_invalidity_columns <= set(sequences.columns):
            target_bins = int(self.targets.shape[1])
            nl = self._validated_counts(sequences, "tgt_n_left_invalid", target_bins)
            nr = self._validated_counts(sequences, "tgt_n_right_invalid", target_bins)
            invalid_target = np.flatnonzero(nl.astype(np.int64) + nr.astype(np.int64) > target_bins)
            if invalid_target.size:
                i = int(invalid_target[0])
                msg = (
                    f"[{species}] tgt_n_left_invalid + tgt_n_right_invalid exceeds target bins={target_bins} "
                    f"at row {i} ({nl[i]} + {nr[i]})."
                )
                logger.error(msg)
                raise InvalidAnnotationError(msg)
            validated_target_invalidity = (nl, nr)
        if validated_target_invalidity is not None and not padding_columns <= set(sequences.columns):
            msg = (
                f"[{species}] target-invalidity metadata requires both 'left_pad' and 'right_pad' "
                "so target and content masks remain consistent."
            )
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        if padding_columns <= set(sequences.columns):
            lp = self._validated_counts(sequences, "left_pad", self.input_length)
            rp = self._validated_counts(sequences, "right_pad", self.input_length)
            invalid_padding = np.flatnonzero(lp.astype(np.int64) + rp.astype(np.int64) > self.input_length)
            if invalid_padding.size:
                i = int(invalid_padding[0])
                msg = (
                    f"[{species}] left_pad + right_pad exceeds input_length={self.input_length} "
                    f"at row {i} ({lp[i]} + {rp[i]})."
                )
                logger.error(msg)
                raise InvalidAnnotationError(msg)
            self._has_target_invalidity = validated_target_invalidity is not None
            if validated_target_invalidity is None:
                logger.warning(
                    "[%s] sequence annotation lacks target-invalidity variable(s); "
                    "'target_mask' will be omitted so training derives it from 'content_mask'.",
                    species,
                )
            nl, nr = (
                validated_target_invalidity
                if validated_target_invalidity is not None
                else (np.zeros(len(sequences), dtype=np.int32), np.zeros(len(sequences), dtype=np.int32))
            )
            wlp, wrp = self._stored_window_padding(sequences, lp, rp)
            self._padding = np.stack([lp, rp, nl, nr, wlp, wrp], axis=1)
        else:
            if self.shift_pad > 0:
                msg = (
                    f"[{species}] the stored window carries a shift_pad={self.shift_pad} flank but the sequence "
                    "annotation has no padding metadata ('left_pad'/'right_pad' and "
                    "'wide_left_pad'/'wide_right_pad'); a shifted crop could not tell flank fill from "
                    "sequence. Rebuild the store, or publish the variables with "
                    "regrex.data.storage.annotation_access.set_annotation_variables."
                )
                logger.error(msg)
                raise InvalidAnnotationError(msg)
            logger.warning(
                "[%s] sequence annotation lacks 'left_pad'/'right_pad' variables; "
                "content_mask will be all-valid and 'target_mask' will be omitted.",
                species,
            )

        self.augmentations = build_augmentations(augmentations)
        # The stored window may be wider than input_length (shift_pad>0), so a cropper
        # always runs first to select the model-input window. Default to a centered crop
        # when the config requested no cropper (e.g. val/test, or shift-free training).
        if not any(isinstance(aug, Cropper) for aug in self.augmentations):
            self.augmentations.insert(0, CenterCrop())
        for aug in self.augmentations:
            aug.validate(self)

        # Similarity (optional)
        self.has_similarity = "similarity" in self.specie_group
        if self.has_similarity:
            self.similarity = self.specie_group["similarity"]
            self.similarity_species = self.similarity.attrs.get("target_species", [])

        logger.info(f"[{species}] {split}: {len(self.indices)} samples")
        logger.info(f"  seq: {self.sequences.shape}, {self.sequences.dtype}")
        logger.info(f"  target: {self.targets.shape}")
        logger.info(f"  similarity: {self.has_similarity}")
        if self.has_similarity:
            logger.info(f"  similarity_species: {self.similarity_species}")

    @classmethod
    def from_dataset_dir(cls, path: str | Path, species: str, split: str, **kwargs: Any) -> "SingleSpecieDataset":
        """Construct from a dataset directory (or a store path) using the canonical layout.

        Resolves ``path`` to its Zarr store -- either the ``*.zarr`` store itself or a dataset
        directory containing one -- then delegates to the normal constructor, which reads the
        dataset's own registered annotations.

        Args:
            path: Dataset directory or the ``*.zarr`` store path.
            species: Species group to load.
            split: ``'train'``, ``'val'``, or ``'test'``.
            **kwargs: Forwarded to :class:`SingleSpecieDataset` (notably the required
                ``split_config``).

        Returns:
            A :class:`SingleSpecieDataset` for the requested species and split.
        """
        store_path = resolve_store_path(path)
        return cls(zarr_root=store_path, split=split, species=species, **kwargs)

    def _compute_split_indices(self, split_config: dict) -> list[int]:
        """Compute split indices based on split configuration.

        Args:
            split_config: Dict with keys:
                - method: 'chromosome' or 'annotation'
                - For chromosome: train_chroms, val_chroms, test_chroms
                - For annotation: column (default 'split'); the dataset's own sequence
                  annotation must carry that variable

        Returns:
            List of zarr indices for this split
        """
        split_method = split_config.get("method")

        if split_method == "chromosome":
            return self._split_by_chromosome(split_config)
        elif split_method == "annotation":
            return self._split_by_annotation(split_config)
        else:
            msg = f"split_config.method must be 'chromosome' or 'annotation', got: {split_method}"
            logger.error(msg)
            raise ValueError(msg)

    def _split_by_chromosome(self, split_config: dict) -> list[int]:
        """Split by chromosome (declarative, no preprocessing needed).

        Args:
            split_config: Must contain {split}_chroms for each split. Chromosomes always come
                from the dataset's own sequence annotation.

                Each ``{split}_chroms`` accepts these forms:
                - an explicit list -> exactly those chromosomes;
                - ``[]`` -> no windows for that split (any split);
                - ``"auto"`` -> **train only**: every chromosome in the data not
                  listed in ``val_chroms``/``test_chroms``. Using ``"auto"`` for
                  ``val_chroms``/``test_chroms`` is an error.
                Only explicit non-string collections on ``val_chroms``/``test_chroms``
                reserve chromosomes away from an ``"auto"`` train split. A missing
                ``val_chroms`` or ``test_chroms`` key reserves nothing; the selected
                split's own ``{split}_chroms`` key is still required.

        Returns:
            List of indices for windows on specified chromosomes
        """
        if self._sequences_ref is None or "chromosome" not in self._sequences.columns:
            msg = (
                f"[{self.species}] split_config.method 'chromosome' needs a sequence annotation with "
                "coordinates; add one with publish_frame or use method: annotation."
            )
            logger.error(msg)
            raise ValueError(msg)
        coords = self._sequences

        # Get chromosome list for this split
        chr_key = f"{self.split}_chroms"
        chr_list = split_config.get(chr_key)

        if chr_list is None:
            msg = (
                f"No '{chr_key}' in split_config. "
                f"Required keys for chromosome split: train_chroms, val_chroms, test_chroms"
            )
            logger.error(msg)
            raise ValueError(msg)

        # 'auto' is train-only: it means "every chromosome in the data not
        # reserved for val/test". Using it on val/test is an error. An explicit
        # [] always means "no windows" for any split (handled below).
        if chr_list == "auto":
            if self.split != "train":
                msg = (
                    f"[{self.species}] 'auto' is only valid for train_chroms, not '{chr_key}'. "
                    f"Use an explicit list, or [] for no windows."
                )
                logger.error(msg)
                raise ValueError(msg)

            # Only explicit non-string collections reserve chromosomes.
            # []/missing reserve nothing. Unsupported scalars/strings are
            # rejected to prevent silent train/val/test leakage.
            def _reserved(value: object, key: str) -> set[str]:
                if value is None:
                    return set()
                if isinstance(value, str):
                    msg = (
                        f"[{self.species}] '{key}' must be a collection of chromosome names "
                        f"(or []/missing), got string {value!r}."
                    )
                    logger.error(msg)
                    raise ValueError(msg)
                if not isinstance(value, Collection) or isinstance(value, Mapping):
                    msg = (
                        f"[{self.species}] '{key}' must be a collection of chromosome names "
                        f"(or []/missing), got {type(value).__name__}."
                    )
                    logger.error(msg)
                    raise ValueError(msg)

                reserved = set()
                for chrom in value:
                    if not isinstance(chrom, str):
                        msg = (
                            f"[{self.species}] '{key}' must contain chromosome names as strings, "
                            f"got element of type {type(chrom).__name__}."
                        )
                        logger.error(msg)
                        raise ValueError(msg)
                    reserved.add(chrom)
                return reserved

            reserved = _reserved(split_config.get("val_chroms"), "val_chroms") | _reserved(
                split_config.get("test_chroms"), "test_chroms"
            )
            chr_list = sorted(set(coords["chromosome"].unique()) - reserved)
            if len(chr_list) == 0:
                msg = (
                    f"[{self.species}] train_chroms is 'auto' but val_chroms/test_chroms "
                    f"cover every chromosome in the data; no chromosomes left for train."
                )
                logger.error(msg)
                raise ValueError(msg)
            logger.info(
                f"[{self.species}] train: 'auto' train_chroms, using all chromosomes not in "
                f"val/test ({len(chr_list)}): {chr_list}"
            )

        # An explicit empty list means "no windows for this split" (any split;
        # e.g. skip validation/test). This is distinct from a missing key, which
        # is still an error.
        if len(chr_list) == 0:
            logger.info(f"[{self.species}] {self.split}: empty chromosome list, no windows assigned")
            return []

        # Filter by chromosome
        indices = coords[coords["chromosome"].isin(chr_list)].index.tolist()

        if len(indices) == 0:
            msg = (
                f"No windows found for split='{self.split}' with chromosomes {chr_list}. "
                f"Available chromosomes: {sorted(coords['chromosome'].unique())}"
            )
            logger.error(msg)
            raise ValueError(msg)

        logger.debug(f"[{self.species}] {self.split}: {len(indices)} windows on chromosomes {chr_list}")
        return indices

    def _split_by_annotation(self, split_config: dict) -> list[int]:
        """Load precomputed splits from a variable on the dataset's own sequence annotation.

        Args:
            split_config: ``column`` (default ``"split"``) names the sequence-annotation
                variable holding train/val/test assignments. Naming the variable lets one
                dataset hold several split schemes at once (e.g. ``split``, ``fold_0``, ...)
                and a config select one. The named variable must carry role ``split``
                (see `regrex.data.storage.annotations`); its values are then guaranteed by the
                annotation's own write-time validation, so they are not re-checked here.

        Returns:
            List of indices for this split, empty when no val/test rows were assigned.

        Raises:
            ValueError: Missing annotation/split role, or no training rows.
        """
        column = split_config.get("column", "split")
        if self._sequences_ref is None:
            msg = (
                f"[{self.species}] split_config.method 'annotation' needs a sequence annotation; "
                "add one with publish_frame, add_annotation_variable, or add_split."
            )
            logger.error(msg)
            raise ValueError(msg)

        available = split_variables(self._sequences_ref.dataset())
        if column not in available:
            msg = (
                f"[{self.species}] sequence annotation has no split variable {column!r} "
                f"(needs {ROLE_SPLIT!r} role); available split variables: {available}."
            )
            logger.error(msg)
            raise ValueError(msg)

        sequences = self._sequences
        split_sequences = sequences[sequences[column] == self.split]

        if len(split_sequences) == 0:
            if self.split in ("val", "test"):
                logger.info("[%s] %s: no rows assigned in annotation column %r.", self.species, self.split, column)
                return []
            available_splits = sequences[column].dropna().unique()
            msg = (
                f"[{self.species}] no windows found for split={self.split!r} in the sequence "
                f"annotation variable {column!r}. Available values: {sorted(available_splits)}."
            )
            logger.error(msg)
            raise ValueError(msg)

        # Use .index which corresponds to zarr indices
        indices = split_sequences.index.tolist()

        logger.debug(f"[{self.species}] {self.split}: {len(indices)} windows (annotation column={column!r})")
        return indices

    def _apply_specificity_filter(self, split_config: dict) -> None:
        """Optionally restrict ``self.indices`` to specific peaks.

        Reads ``split_config["specificity_filter"]`` and, when enabled and the current split is
        listed in ``apply_to``, intersects the base split indices with rows where the (already
        loaded) sequence annotation's ``is_specific`` variable is ``True``.

        Split-config schema::

            specificity_filter:
              enabled: bool              # default false; no-op when false
              apply_to: [train, val, test]   # default: all three
        """
        filt_cfg = split_config.get("specificity_filter") or {}
        if not filt_cfg.get("enabled", False):
            return

        apply_to = filt_cfg.get("apply_to", ["train", "val", "test"])
        if self.split not in apply_to:
            logger.debug(
                f"[{self.species}][{self.split}] specificity_filter enabled but split not in "
                f"apply_to={apply_to}; skipping filter."
            )
            return

        if "is_specific" not in self._sequences.columns:
            msg = (
                f"[{self.species}] specificity_filter is enabled but the sequence annotation has "
                "no 'is_specific' variable; run scripts/compute_specificity.py to compute it."
            )
            logger.error(msg)
            raise ValueError(msg)

        values = self._sequences["is_specific"].to_numpy()
        if values.dtype.kind != "b":
            msg = f"[{self.species}] 'is_specific' must contain boolean values, got dtype {values.dtype}."
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        mask = values

        before = len(self.indices)
        self.indices = [i for i in self.indices if mask[i]]
        after = len(self.indices)

        if before > 0 and after == 0:
            msg = (
                f"[{self.species}][{self.split}] specificity_filter removed all {before} "
                "windows. Loosen the threshold or check that the sequence annotation matches this split."
            )
            logger.error(msg)
            raise ValueError(msg)

        logger.info(
            f"[{self.species}][{self.split}] specificity_filter: {after}/{before} windows kept "
            f"({100.0 * after / max(1, before):.1f}%)"
        )

    @property
    def annotation_identity(self) -> dict[str, object]:
        """Content identity of the sequence and tracks annotations this dataset read.

        A verified annotation reuses its registered digest; one read with
        ``verify_annotations=False`` is digested from disk instead and marked ``verified: False``,
        so an evaluation cache is never reused when the masks or row selection it was built from
        changed without a corresponding registration.

        Paths never enter the identity, so relocating a dataset does not invalidate caches. The
        optional sequences axis is omitted when it was not registered. Tracks are always
        present because they are required to construct this dataset.
        """
        identity: dict[str, object] = {}
        if self._sequences_ref is not None:
            identity["sequences"] = self._sequences_ref.identity()
        identity["tracks"] = self._tracks_ref.identity()
        return identity

    def _validated_counts(self, sequences: pd.DataFrame, name: str, upper_bound: int) -> np.ndarray:
        """Return one runtime count column after strict integer and range validation."""
        values = sequences[name].to_numpy()
        if values.dtype.kind not in "iu":
            msg = f"[{self.species}] {name!r} must contain integers, got dtype {values.dtype}."
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        negative = np.flatnonzero(values < 0)
        if negative.size:
            i = int(negative[0])
            msg = f"[{self.species}] {name!r} must be nonnegative; row {i} holds {values[i]}."
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        too_large = np.flatnonzero(values > upper_bound)
        if too_large.size:
            i = int(too_large[0])
            msg = f"[{self.species}] {name!r} exceeds its bound {upper_bound}; row {i} holds {values[i]}."
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        return values.astype(np.int32)

    def _stored_window_padding(
        self, sequences: pd.DataFrame, left_pad: np.ndarray, right_pad: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Padding of the full stored (``shift_pad``-widened) row, validated against the central pads.

        With ``shift_pad == 0`` the stored row is the model-input window, so the central pads
        apply when the store predates ``wide_left_pad``/``wide_right_pad``. With ``shift_pad > 0``
        the variables are required: the flanks may hold chromosome-end fill that the central pads
        do not describe, and inventing content there would mark padding as biological.
        """
        species = self.species
        l_wide = self.input_length + 2 * self.shift_pad
        if not {"wide_left_pad", "wide_right_pad"} <= set(sequences.columns):
            if self.shift_pad > 0:
                msg = (
                    f"[{species}] the stored window carries a shift_pad={self.shift_pad} flank but the sequence "
                    "annotation lacks 'wide_left_pad'/'wide_right_pad'; a shifted crop could not tell flank fill "
                    "from sequence. Rebuild the store, or publish the variables with "
                    "regrex.data.storage.annotation_access.set_annotation_variables."
                )
                logger.error(msg)
                raise InvalidAnnotationError(msg)
            return left_pad.copy(), right_pad.copy()
        wide_left = self._validated_counts(sequences, "wide_left_pad", l_wide)
        wide_right = self._validated_counts(sequences, "wide_right_pad", l_wide)
        too_wide = np.flatnonzero(wide_left.astype(np.int64) + wide_right.astype(np.int64) > l_wide)
        if too_wide.size:
            i = int(too_wide[0])
            msg = (
                f"[{species}] wide_left_pad + wide_right_pad exceeds the stored width {l_wide} "
                f"at row {i} ({wide_left[i]} + {wide_right[i]})."
            )
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        # The central window is stored_row[shift_pad : shift_pad + input_length], so its padding
        # is the stored padding minus the flank it does not see.
        expected_left = np.maximum(wide_left.astype(np.int64) - self.shift_pad, 0)
        expected_right = np.maximum(wide_right.astype(np.int64) - self.shift_pad, 0)
        mismatch = np.flatnonzero((expected_left != left_pad) | (expected_right != right_pad))
        if mismatch.size:
            i = int(mismatch[0])
            msg = (
                f"[{species}] stored-window padding disagrees with the central padding at row {i}: "
                f"wide ({wide_left[i]}, {wide_right[i]}) with shift_pad={self.shift_pad} implies central "
                f"({expected_left[i]}, {expected_right[i]}), annotation has ({left_pad[i]}, {right_pad[i]})."
            )
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        return wide_left, wide_right

    def target_transform_params(self) -> SoftClipParams | None:
        """Per-track soft-clip params describing the stored target space, if recorded.

        ``None`` means the target space is *unknown*, not that it is raw coverage: a zarr
        converted from published TFRecords before these attrs were persisted still holds
        squashed targets, and its parameters simply cannot be recovered from the store.
        Callers must not treat a missing record as "no inverse needed".
        """
        if f"{ZARR_ATTR_PREFIX}clip_soft" not in self.targets.attrs:
            return None
        return SoftClipParams.from_zarr_attrs({**self.targets.attrs, "celltype_names": self.celltype_names})

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        zarr_idx = self.indices[idx]

        # Load the full stored window: (input_length + 2 * shift_pad).
        if self.sequences.dtype == np.uint8 or self.sequences.dtype == np.int8:
            # Indices mode - convert to int64 for embedding lookup
            stored_seq = torch.from_numpy(self.sequences[zarr_idx].astype(np.int64))
        else:
            # One-hot mode - keep as float32
            stored_seq = torch.from_numpy(self.sequences[zarr_idx])

        target = torch.from_numpy(self.targets[zarr_idx])

        # Compute geometric content_mask (L_wide,) and target_mask (T,) from
        # per-window padding stored in the sequence annotation.  The content_mask
        # marks synthetic fill (chromosome-end padding) as False; real genomic
        # bases — including ambiguous N — are True.  The same crop/shift/RC
        # applied to seq must be applied to content_mask.
        L_wide = stored_seq.shape[0]
        T = target.shape[0]

        if self._padding is not None:
            n_left_inv, n_right_inv, wide_left_pad, wide_right_pad = (
                int(self._padding[zarr_idx, 2]),
                int(self._padding[zarr_idx, 3]),
                int(self._padding[zarr_idx, 4]),
                int(self._padding[zarr_idx, 5]),
            )
        else:
            n_left_inv = n_right_inv = wide_left_pad = wide_right_pad = 0

        # content_mask over the full stored L_wide window, from the stored-window padding:
        # chromosome-end fill occupies [0, wide_left_pad) and [L_wide - wide_right_pad, L_wide),
        # including any fill inside the shift_pad flanks. The cropper then applies the same
        # crop/shift to seq and content_mask, so every served window masks exactly its fill.
        content_mask = torch.ones(L_wide, dtype=torch.bool)
        if wide_left_pad > 0:
            content_mask[:wide_left_pad] = False
        if wide_right_pad > 0:
            content_mask[L_wide - wide_right_pad :] = False

        sample: dict[str, Any] = {
            "seq": stored_seq,
            "target": target,
            "content_mask": content_mask,
            "index": zarr_idx,
            "reverse_complemented": False,
            "shift": 0,
        }
        if self.target_coordinates is not None:
            sample["target_coordinates"] = torch.tensor(self.target_coordinates, dtype=torch.long)
        if self._has_target_invalidity:
            # target_mask over the T target bins; edge bins that fall outside the
            # real genomic span are invalid.
            target_mask = torch.ones(T, dtype=torch.bool)
            if n_left_inv > 0:
                target_mask[:n_left_inv] = False
            if n_right_inv > 0:
                target_mask[-n_right_inv:] = False
            sample["target_mask"] = target_mask

        # A cropper always runs first (guaranteed in __init__), selecting the
        # input_length window from the stored flanked store; every later augmentation
        # operates on that final crop. Cropped bases are real sequence (or the
        # chromosome-end pad fill from build), never zero-padded.
        for aug in self.augmentations:
            sample = aug(sample)

        # Add similarity if available
        if self.has_similarity:
            similarity = torch.from_numpy(self.similarity[zarr_idx])
            sample["similarity"] = similarity
            sample["similarity_species"] = self.similarity_species

        return sample


class MultiSpecieRandomDataset(Dataset):
    """
    Multi-species dataset with random sampling (no orthology grouping).

    Use for: Baseline multi-species training without orthology constraints.
    Each batch contains random sequences from all species.

    Strategy: Samples independently from each species, creating bundled batches
    of the form {specie1: batch1, specie2: batch2, ...}
    """

    def __init__(
        self,
        zarr_root: str | Path,
        split: str,
        species_list: list[str],
        split_config: dict,
        samples_per_specie: int | None = None,
        seed: int = 42,
        augmentations: Sequence[str | Mapping | Augmentation] | None = None,
        target_array: str = "target",
        verify_annotations: bool = True,
        *,
        _validation: ValidationSession | None = None,
    ):
        """
        Args:
            zarr_root: Dataset directory or the ``*.zarr`` store inside it
            split: 'train', 'val', or 'test'
            species_list: List of species to include
            split_config: Split configuration (passed to SingleSpecieDataset)
            target_array: Source or published derived target array to load.
            samples_per_specie: Number of samples per species per epoch.
                              If None, uses the smallest dataset size.
            seed: Random seed for epoch sampling
            augmentations: Forwarded to each per-species SingleSpecieDataset (see its
                docstring). Must be a raw spec (name/mapping entries), not pre-built
                `Augmentation` instances — each species gets its own freshly-built
                instances so per-species state (e.g. `StochasticShift`'s effective
                `max_shift` after `validate`) can't leak across species.
            verify_annotations: Forwarded to each per-species SingleSpecieDataset.
        """
        store_path = resolve_store_path(zarr_root)
        self.zarr_root = store_path if is_remote(store_path) else Path(store_path)
        self.split = split
        self.species_list = species_list
        self.seed = seed
        self.epoch = 0

        # Create a SingleSpecieDataset for each species
        self.datasets = {}
        self.dataset_sizes = {}
        self.celltype_names = {}

        for species in species_list:
            dataset = SingleSpecieDataset(
                zarr_root=store_path,
                split=split,
                species=species,
                split_config=split_config,
                target_array=target_array,
                augmentations=augmentations,
                verify_annotations=verify_annotations,
                _validation=_validation,
            )

            self.datasets[species] = dataset
            self.dataset_sizes[species] = len(dataset)
            self.celltype_names[species] = dataset.celltype_names

        empty_species = [name for name, size in self.dataset_sizes.items() if size == 0]
        if split in ("val", "test") and empty_species and len(empty_species) != len(species_list):
            nonempty_species = [name for name, size in self.dataset_sizes.items() if size > 0]
            msg = (
                f"[{split}] cannot bundle empty species {empty_species} with nonempty species {nonempty_species}. "
                "Select species with rows for this split, or provide rows for every bundled species."
            )
            logger.error(msg)
            raise ValueError(msg)

        # Bundles require one row per species; an entirely absent evaluation split has no bundles.
        if split in ("val", "test") and len(empty_species) == len(species_list):
            self.samples_per_specie = 0
            logger.info("[%s] All species have empty splits; no evaluation samples.", split)
        elif samples_per_specie is None:
            # Use smallest dataset to avoid over-sampling any species
            self.samples_per_specie = min(self.dataset_sizes.values())
            logger.info(f"[{split}] Using smallest dataset size: {self.samples_per_specie}")
        else:
            self.samples_per_specie = samples_per_specie
            logger.info(f"[{split}] Using custom samples_per_specie: {self.samples_per_specie}")

        # Log dataset composition
        logger.info(f"[{split}] Multi-species dataset:")
        for species in species_list:
            logger.info(f"  {species}: {self.dataset_sizes[species]:,} samples")
        logger.info(f"  Epoch length: {self.samples_per_specie:,} samples per species")

        # Generate the per epoch indices for each species
        self._generate_epoch_indices()

    def _generate_epoch_indices(self):
        """
        Generate random sampling indices for the current epoch.

        Creates balanced sampling across species by selecting `samples_per_specie`
        sequences from each species. This ensures:

        (1) equal representation from all species per epoch,
        (2) full data coverage: Over multiple epochs, all sequences are seen,
        (3) DDP consistency: Deterministic sampling synchronized across all GPUs

        Sampling Strategy
        -----------------
        - If N_species >= samples_per_specie: Sample WITHOUT replacement (preferred)
        - If N_species < samples_per_specie: Sample WITH replacement (over-sampling)

        Example
        -------
        Given:
            - Species A: 1000 samples
            - Species B: 800 samples
            - Species C: 1200 samples
            - samples_per_specie: 800 (minimum)

        Result per epoch:
            - Species A: 800 random samples (without replacement)
            - Species B: all 800 samples
            - Species C: 800 random samples (without replacement)

        After ~2 epochs: All data from A and C seen; B seen twice
        """
        # Use epoch-specific seed for reproducibility across DDP ranks
        rng = np.random.default_rng(self.seed + self.epoch)

        self.sampling_indices = {}

        for species in self.species_list:
            dataset_size = self.dataset_sizes[species]

            if self.samples_per_specie <= dataset_size:
                # Sample WITHOUT replacement (preferred)
                indices = rng.choice(
                    dataset_size,
                    size=self.samples_per_specie,
                    replace=False,
                )
            else:
                # Sample WITH replacement if needed
                indices = rng.choice(
                    dataset_size,
                    size=self.samples_per_specie,
                    replace=True,
                )
                if self.epoch == 0:  # Only warn once
                    logger.warning(
                        f"[{species}] Only {dataset_size} samples available, "
                        f"but sampling {self.samples_per_specie} (with replacement)"
                    )

            self.sampling_indices[species] = indices

        logger.debug(f"[{self.split}] Generated sampling indices for epoch {self.epoch}")

    def set_epoch(self, epoch: int):
        """Set the epoch number and regenerate sampling indices.

        This is called automatically by Lightning's DistributedSampler in DDP,
        or by our custom sampler in single-GPU training."""
        self.epoch = epoch
        self._generate_epoch_indices()
        logger.info(f"[{self.split}] Set epoch={epoch}, regenerated sampling indices")

    def __len__(self):
        """Length is samples_per_specie (not total across all species)."""
        return self.samples_per_specie

    def __getitem__(self, idx) -> dict[str, dict[str, Any]]:
        """Return bundled batch: one sample from each species."""
        if idx >= self.samples_per_specie:
            # Refresh indices if we've exhausted the epoch
            self._refresh_indices()
            idx = idx % self.samples_per_specie

        bundled_sample = {}

        for species in self.species_list:
            # Get the pre-sampled index for this species
            specie_idx = self.sampling_indices[species][idx]

            # Get sample from corresponding dataset
            sample = self.datasets[species][specie_idx]

            bundled_sample[species] = sample

        return bundled_sample


class MultiSpecieEpochSampler(Sampler):
    """
    Sampler that propagates epoch changes to the dataset.

    In DDP, Lightning will wrap this with DistributedSampler automatically,
    which will call set_epoch() on this sampler, which then propagates to the dataset.

    That is needed to ensure that epoch is updated and that the correct subsampling in the multi-species dataset is applied.
    """

    def __init__(self, dataset: MultiSpecieRandomDataset, shuffle: bool = True):
        self.dataset = dataset
        self.shuffle = shuffle
        self.epoch = 0

    def __iter__(self):
        # Update dataset's epoch before iteration
        self.dataset.set_epoch(self.epoch)

        indices = list(range(len(self.dataset)))

        if self.shuffle:
            # Shuffle the order in which we access the pre-sampled indices
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()

        return iter(indices)

    def __len__(self):
        return len(self.dataset)

    def set_epoch(self, epoch: int):
        """Called by Lightning's DistributedSampler in DDP."""
        self.epoch = epoch


def collate_multispecies_random(batch_list):
    """
    Custom collate function for multi-species random batches.

    Input: List of bundled samples from __getitem__
        [
            {specie1: sample, specie2: sample, ...},
            {specie1: sample, specie2: sample, ...},
            ...
        ]

    Output: Bundled batch
        {
            specie1: {seq: (B,L), target: (B,output_bins,C), ...},
            specie2: {seq: (B,L), target: (B,output_bins,C), ...},
            ...
        }
    """
    if len(batch_list) == 0:
        return {}

    # Get species list from first item
    species_list = list(batch_list[0].keys())

    bundled_batch = {}

    for species in species_list:
        # Collect all samples for this species across the batch
        specie_samples = [item[species] for item in batch_list]

        # Stack tensors for this species
        specie_batch = {}

        # Stack each field
        for key in specie_samples[0].keys():
            if key in ["species", "index", "reverse_complemented", "shift"]:
                # Non-tensor fields: keep as list
                specie_batch[key] = [s[key] for s in specie_samples]
            elif key == "similarity_species":
                # This should be the same for all samples, just take first
                specie_batch[key] = specie_samples[0][key]
            else:
                # Tensor fields: stack along batch dimension
                specie_batch[key] = torch.stack([s[key] for s in specie_samples])

        bundled_batch[species] = specie_batch

    return bundled_batch
