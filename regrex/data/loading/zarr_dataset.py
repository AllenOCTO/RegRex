"""
Multi-mode datasets for single and multi-species Enformer training.
"""

from collections.abc import Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DistributedSampler, Sampler

from regrex.data.loading.augmentations import Augmentation, CenterCrop, Cropper, build_augmentations
from regrex.data.storage.annotation_storage import AnnotationRef, resolve
from regrex.data.storage.annotations import (
    PADDING_VARIABLES,
    ROLE_SPLIT,
    InvalidAnnotationError,
    MissingAnnotationError,
    split_variables,
)
from regrex.data.storage.data_view import selected_positions, selection_for_species
from regrex.data.storage.dataset import resolve_store_path
from regrex.data.storage.dataset_store import AnnotationInventory, open_store, read_inventory
from regrex.data.storage.sequence_inputs import sequence_padding, validated_counts
from regrex.data.storage.store_arrays import SelectedTrackReader, stored_shift_pad, validate_species_arrays
from regrex.data.storage.target_storage import resolve_target_array
from regrex.data.storage.validation_session import ValidationSession
from regrex.data.targets.target_geometry import resolve_target_coordinates
from regrex.data.targets.target_transforms import ZARR_ATTR_PREFIX, SoftClipParams
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import is_remote, rparent
from regrex.utils.sequence_utils import content_mask_for_padding

logger = setup_logger(__name__)


def build_celltype_union_mapping(
    zarr_root: str | Path, species_list: list[str], selection: Mapping[str, object] | None = None
) -> dict:
    """Build a union mapping of track (cell type) names across species, from each species'
    tracks annotation (see :mod:`regrex.data.storage.annotations`)."""
    store_path = resolve_store_path(zarr_root)
    selections = selection_for_species(selection, species_list, label="Track union")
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
        if species in selections:
            positions = selected_positions(
                store_path,
                species,
                selections[species],
                n_tracks=len(celltypes),
                n_sequences=root[species]["seq"].shape[0],
                label="Track union",
                require_nonempty=True,
            )
            if "tracks" in positions:
                celltypes = [celltypes[i] for i in positions["tracks"]]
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
        selection: Mapping[str, object] | None = None,
        *,
        _validation: ValidationSession | None = None,
    ) -> None:
        """
        Args:
            zarr_root: Dataset directory or the ``*.zarr`` store inside it
            split: 'train', 'val', or 'test'
            species: Species name
            split_config: Split configuration (see _compute_split_indices)
            target_array: Source or published derived target array to load.
            selection: Recorded Data selection, applied after splitting and before specificity filtering.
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
        self.tracks = self._tracks_ref.read()
        self._stored_celltype_names = list(self.tracks["track_id"])
        positions = (
            selected_positions(
                store_path,
                species,
                selection,
                n_tracks=len(self.tracks),
                n_sequences=seq_len,
                label=f"[{species}] loader",
                require_nonempty=True,
            )
            if selection is not None
            else {}
        )
        self.track_indices = positions["tracks"].tolist() if "tracks" in positions else None
        if self.track_indices is not None:
            self.tracks = self.tracks.take(self.track_indices)
        self.celltype_names = list(self.tracks["track_id"])

        # Compute split indices based on configuration
        self.indices = self._compute_split_indices(split_config)
        if "sequences" in positions:
            split_rows = set(self.indices)
            self.indices = [int(row) for row in positions["sequences"] if row in split_rows]
            if split == "train" and not self.indices:
                msg = f"[{species}] selection.sequences contains no training rows after splitting."
                logger.error(msg)
                raise ValueError(msg)

        # Optional per-sequence specificity filter (applied on top of the base split).
        self._apply_specificity_filter(split_config)

        # Get arrays. The required tracks annotation is the authoritative target-label source.
        self.sequences = self.specie_group["seq"]
        self.targets = resolve_target_array(self.specie_group, target_array, track_names=self._stored_celltype_names)
        self._read_selected_tracks = (
            SelectedTrackReader(self.targets, self.track_indices) if self.track_indices is not None else None
        )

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
        padding = sequence_padding(sequences, self.input_length, self.shift_pad, label=f"[{species}]")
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
            nl = validated_counts(sequences, "tgt_n_left_invalid", target_bins, label=f"[{species}]")
            nr = validated_counts(sequences, "tgt_n_right_invalid", target_bins, label=f"[{species}]")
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
        if validated_target_invalidity is not None and not set(PADDING_VARIABLES) <= set(sequences.columns):
            msg = (
                f"[{species}] target-invalidity metadata requires both 'left_pad' and 'right_pad' "
                "so target and content masks remain consistent."
            )
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        if padding is not None:
            lp, rp, wlp, wrp = padding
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
            self._padding = np.stack([lp, rp, nl, nr, wlp, wrp], axis=1)
        else:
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
                f"no 'is_specific' variable. Run Data(zarr_root).select(species={self.species!r})"
                ".compute_specificity(persist=True) before loading this split."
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

    def target_transform_params(self) -> SoftClipParams | None:
        """Per-track soft-clip params describing the stored target space, if recorded.

        ``None`` means the target space is *unknown*, not that it is raw coverage: a zarr
        converted from published TFRecords before these attrs were persisted still holds
        squashed targets, and its parameters simply cannot be recovered from the store.
        Callers must not treat a missing record as "no inverse needed".
        """
        if f"{ZARR_ATTR_PREFIX}clip_soft" not in self.targets.attrs:
            return None
        params = SoftClipParams.from_zarr_attrs({**self.targets.attrs, "celltype_names": self._stored_celltype_names})
        return params.select(self.track_indices) if self.track_indices is not None else params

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

        target = torch.from_numpy(
            self.targets[zarr_idx] if self._read_selected_tracks is None else self._read_selected_tracks(zarr_idx)
        )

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
        content_mask = torch.from_numpy(
            content_mask_for_padding(np.array([wide_left_pad]), np.array([wide_right_pad]), L_wide)[0]
        )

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


class SpeciesRows(NamedTuple):
    """One rank's rows of one species for a single optimizer step."""

    species: str
    rows: tuple[int, ...]


class MultiSpecieRandomDataset(Dataset):
    """Bundle rows from several species, one sample per species per item.

    Use for: Baseline multi-species training without orthology constraints.

    An integer index ``i`` returns row ``i`` of every species with more than ``i`` rows, so
    ``range(len(dataset))`` visits every row of every species exactly once; validation, test and
    evaluation iterate this way. Training indexes with ``{species: row}`` mappings drawn by
    :class:`MultiSpecieEpochSampler`. The dataset keeps no per-epoch state, so DataLoader worker
    copies cannot go stale.
    """

    def __init__(
        self,
        zarr_root: str | Path,
        split: str,
        species_list: list[str],
        split_config: dict,
        augmentations: Sequence[str | Mapping | Augmentation] | None = None,
        target_array: str = "target",
        verify_annotations: bool = True,
        selection: Mapping[str, object] | None = None,
        *,
        _validation: ValidationSession | None = None,
    ) -> None:
        """
        Args:
            zarr_root: Dataset directory or the ``*.zarr`` store inside it
            split: 'train', 'val', or 'test'
            species_list: List of species to include
            split_config: Split configuration (passed to SingleSpecieDataset)
            target_array: Source or published derived target array to load.
            augmentations: Forwarded to each per-species SingleSpecieDataset (see its
                docstring). Must be a raw spec (name/mapping entries), not pre-built
                `Augmentation` instances — each species gets its own freshly-built
                instances so per-species state (e.g. `StochasticShift`'s effective
                `max_shift` after `validate`) can't leak across species.
            verify_annotations: Forwarded to each per-species SingleSpecieDataset.
            selection: Recorded Data selection, applied only to its named species.
        """
        store_path = resolve_store_path(zarr_root)
        self.zarr_root = store_path if is_remote(store_path) else Path(store_path)
        self.split = split
        self.species_list = species_list
        selections = selection_for_species(selection, species_list, label="Multi-species loader")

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
                selection=selections.get(species),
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

        logger.info(f"[{split}] Multi-species dataset:")
        for species in species_list:
            logger.info(f"  {species}: {self.dataset_sizes[species]:,} samples")

    def __len__(self) -> int:
        """Number of integer indices: the largest species' row count."""
        return max(self.dataset_sizes.values(), default=0)

    def __getitem__(self, idx: int | Mapping[str, int] | SpeciesRows) -> Any:
        """Return the samples selected by ``idx``.

        An integer index or a ``{species: row}`` mapping returns one ``{species: sample}`` bundle.
        A :class:`SpeciesRows` batch index, drawn by :class:`SingleSpecieStepSampler`, returns a
        list of one-species bundles, ``[{species: sample}, ...]``, for
        :func:`collate_multispecies_random` to batch.
        """
        if isinstance(idx, SpeciesRows):
            if idx.species not in self.datasets:
                msg = f"[{self.split}] unknown species {idx.species!r} in index; dataset holds {self.species_list}."
                logger.error(msg)
                raise KeyError(msg)
            dataset = self.datasets[idx.species]
            return [{idx.species: dataset[row]} for row in idx.rows]
        if isinstance(idx, Mapping):
            unknown = sorted(set(idx) - set(self.species_list))
            if unknown:
                msg = f"[{self.split}] unknown species {unknown} in index; dataset holds {self.species_list}."
                logger.error(msg)
                raise KeyError(msg)
            rows = {species: int(row) for species, row in idx.items()}
        else:
            if not 0 <= idx < len(self):
                raise IndexError(f"[{self.split}] index {idx} out of range for {len(self)} bundles")
            rows = {species: idx for species in self.species_list if idx < self.dataset_sizes[species]}
        return {species: self.datasets[species][row] for species, row in rows.items()}


class MultiSpecieEpochSampler(Sampler[dict[str, int]]):
    """Draw each training epoch's per-species rows in the main process.

    Each epoch samples ``samples_per_specie`` rows of every species from ``(seed, epoch)``, without
    replacement when the species has enough rows, and yields one ``{species: row}`` mapping per
    item. Lightning calls :meth:`set_epoch` before every epoch, also through its DDP sampler wrapper,
    so larger species contribute a new random subset each epoch and all ranks draw the same one.
    """

    def __init__(self, dataset_sizes: Mapping[str, int], seed: int, samples_per_specie: int | None = None):
        """
        Args:
            dataset_sizes: Row count of each species.
            seed: Experiment seed; each epoch draws from ``(seed, epoch)``.
            samples_per_specie: Rows per species per epoch; ``None`` uses the smallest species' count.
        """
        self.dataset_sizes = dict(dataset_sizes)
        self.seed = seed
        self.epoch = 0
        if samples_per_specie is None:
            samples_per_specie = min(self.dataset_sizes.values(), default=0)
            logger.info(f"Multi-species epoch: {samples_per_specie:,} samples per species (smallest species)")
        else:
            logger.info(f"Multi-species epoch: {samples_per_specie:,} samples per species (configured)")
        empty = [species for species, size in self.dataset_sizes.items() if size == 0]
        if samples_per_specie < 0 or (samples_per_specie > 0 and empty):
            msg = (
                f"Cannot draw {samples_per_specie} samples per species from sizes {self.dataset_sizes}. "
                "Set samples_per_specie to a non-negative count and give every species training rows."
            )
            logger.error(msg)
            raise ValueError(msg)
        self.samples_per_specie = samples_per_specie
        for species, size in self.dataset_sizes.items():
            if size < samples_per_specie:
                logger.warning(
                    f"[{species}] Only {size} samples available; sampling {samples_per_specie} with replacement"
                )

    def __iter__(self) -> Iterator[dict[str, int]]:
        rng = np.random.default_rng((self.seed, self.epoch))
        n = self.samples_per_specie
        rows = {species: rng.choice(size, size=n, replace=n > size) for species, size in self.dataset_sizes.items()}
        for i in range(n):
            yield {species: int(species_rows[i]) for species, species_rows in rows.items()}

    def __len__(self) -> int:
        return self.samples_per_specie

    def set_epoch(self, epoch: int) -> None:
        """Select the epoch whose rows the next iteration draws."""
        self.epoch = epoch


class SingleSpecieStepSampler(DistributedSampler):
    """Yield one single-species batch per optimizer step, using each training row at most once per epoch.

    Use for: multi-species training where each optimizer step sees one species (Baskerville-style
    batches), selected with ``ZarrDataModule(species_batching="single")``.

    Each epoch permutes every species' rows from ``(seed, epoch)`` and cuts each permutation into
    global batches of ``batch_size * num_replicas`` rows. The global batches of all species are
    then shuffled together from the same generator, so species interleave in a seeded order. Every
    rank derives the same step list and takes its own contiguous slice of each global batch, so all
    ranks train the same species at every step on disjoint rows.

    No row is repeated within an epoch. Incomplete global batches: a species' last global batch
    keeps its ``r`` remaining rows and is split as evenly as possible across ranks (per-rank sizes
    differ by at most one). When ``r < num_replicas`` some rank would get no row, so that tail is
    dropped: at most ``num_replicas - 1`` rows per species per epoch go unseen (none on a single
    process), and the permutation makes them different rows each epoch. With ``drop_last`` a step
    is also dropped when any rank's batch would be smaller than ``batch_size``. Each epoch logs the
    dropped row count per species. Uneven per-rank sizes are reweighted in the training step so the
    gradient is the global supervised mean.

    Each yielded item is a :class:`SpeciesRows` batch index for this rank, so the DataLoader is
    built with ``batch_size=None``. Subclassing :class:`~torch.utils.data.DistributedSampler` makes
    Lightning keep this sampler instead of wrapping it (its documented ``use_distributed_sampler``
    behaviour); Lightning calls :meth:`set_epoch` before every epoch.
    """

    def __init__(
        self,
        dataset_sizes: Mapping[str, int],
        batch_size: int,
        seed: int,
        *,
        num_replicas: int | None = None,
        rank: int | None = None,
        drop_last: bool = False,
    ):
        """
        Args:
            dataset_sizes: Training row count of each species, in a rank-independent order.
            batch_size: Rows per rank per step.
            seed: Experiment seed; each epoch's order is drawn from ``(seed, epoch)``.
            num_replicas: Number of ranks; defaults to the initialised process group, else 1.
            rank: This process's rank; defaults to the initialised process group, else 0.
            drop_last: Drop steps whose per-rank batch would be smaller than ``batch_size``.

        Raises:
            ValueError: ``batch_size`` is not positive, the rank is out of range, or a species has
                fewer training rows than there are ranks.
        """
        distributed = dist.is_available() and dist.is_initialized()
        if num_replicas is None:
            num_replicas = dist.get_world_size() if distributed else 1
        if rank is None:
            rank = dist.get_rank() if distributed else 0
        self.dataset_sizes = {species: int(size) for species, size in dataset_sizes.items()}
        if batch_size < 1:
            msg = f"Single-species steps need a positive batch_size; got {batch_size}."
            logger.error(msg)
            raise ValueError(msg)
        too_small = {species: size for species, size in self.dataset_sizes.items() if size < num_replicas}
        if too_small:
            msg = (
                f"Single-species steps give every one of {num_replicas} ranks a distinct row, but species "
                f"{too_small} have fewer training rows. Use fewer ranks or drop these species."
            )
            logger.error(msg)
            raise ValueError(msg)
        # DistributedSampler validates the rank and stores num_replicas/rank/seed/epoch/drop_last.
        super().__init__(
            range(sum(self.dataset_sizes.values())),  # type: ignore[arg-type]
            num_replicas=num_replicas,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=drop_last,
        )
        self.batch_size = batch_size

    def _counts(self, size: int) -> tuple[int, int]:
        """Return ``(steps, rows_left_out)`` for a species of ``size`` rows, without building index arrays."""
        full, tail = divmod(size, self.batch_size * self.num_replicas)
        keep_tail = tail >= self.num_replicas and not self.drop_last
        return full + int(keep_tail), 0 if keep_tail else tail

    def _global_batches(self, rows: np.ndarray) -> list[np.ndarray]:
        """Cut one species' permuted rows into this epoch's global batches (see :meth:`_counts`)."""
        width = self.batch_size * self.num_replicas
        steps, _ = self._counts(len(rows))
        return [rows[i * width : (i + 1) * width] for i in range(steps)]

    def epoch_steps(self) -> list[tuple[str, np.ndarray]]:
        """Return this epoch's ``(species, global_batch_rows)`` steps, identical on every rank."""
        rng = np.random.default_rng((self.seed, self.epoch))
        steps = [
            (species, batch)
            for species, size in self.dataset_sizes.items()
            for batch in self._global_batches(rng.permutation(size))
        ]
        return [steps[i] for i in rng.permutation(len(steps))]

    def dropped_rows_per_species(self) -> dict[str, int]:
        """Training rows per species that this epoch's steps leave out (see the class docstring)."""
        return {species: self._counts(size)[1] for species, size in self.dataset_sizes.items()}

    def steps_per_species(self) -> dict[str, int]:
        """Optimizer steps each species contributes per epoch."""
        return {species: self._counts(size)[0] for species, size in self.dataset_sizes.items()}

    def _rank_rows(self, batch: np.ndarray) -> tuple[int, ...]:
        base, extra = divmod(len(batch), self.num_replicas)
        start = self.rank * base + min(self.rank, extra)
        return tuple(int(row) for row in batch[start : start + base + (self.rank < extra)])

    def __iter__(self) -> Iterator[SpeciesRows]:  # type: ignore[override]
        steps = self.epoch_steps()
        if self.rank == 0:
            logger.info(
                f"Epoch {self.epoch}: {len(steps):,} single-species steps per rank {self.steps_per_species()}; "
                f"rows left out {self.dropped_rows_per_species()}"
            )
        for species, batch in steps:
            yield SpeciesRows(species, self._rank_rows(batch))

    def __len__(self) -> int:
        return sum(self.steps_per_species().values())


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

    # Evaluation bundles omit a species once its rows are exhausted, so items may differ.
    species_list = list(dict.fromkeys(species for item in batch_list for species in item))

    bundled_batch = {}

    for species in species_list:
        specie_samples = [item[species] for item in batch_list if species in item]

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
