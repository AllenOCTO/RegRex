"""
Multi-mode datasets for single and multi-species Enformer training.
"""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import zarr
from torch.utils.data import Dataset, Sampler

from regrex.data.augmentations import Augmentation, CenterCrop, Cropper, build_augmentations
from regrex.data.dataset import resolve_store_path, resolve_table_path
from regrex.data.specificity import load_specificity_mask
from regrex.data.table_inventory import (
    TableEntry,
    TableInventory,
    TableKind,
    read_inventory,
    table_digest,
    verify_entry,
)
from regrex.data.target_storage import resolve_target_array
from regrex.data.target_transforms import ZARR_ATTR_PREFIX, SoftClipParams
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import is_remote, path_exists, rparent, rrelative, rsame

logger = setup_logger(__name__)


def build_celltype_union_mapping(zarr_root: Path, species_list: list[str]) -> dict:
    """Build mapping of cell types across species."""
    zarr_group = zarr.open(str(zarr_root), mode="r")

    # Collect cell types per species
    specie_celltypes = {}
    all_celltypes = set()

    for species in species_list:
        specie_group = zarr_group[species]

        # Get cell type names from metadata
        if "celltype_names" in specie_group.attrs:
            celltypes = specie_group.attrs["celltype_names"]
        elif "celltype_names" in specie_group["target"].attrs:
            celltypes = specie_group["target"].attrs["celltype_names"]
        else:
            msg = f"No celltype_names metadata found for {species}"
            logger.error(msg)
            raise ValueError(msg)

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
    """

    def __init__(
        self,
        zarr_root: str | Path,
        split: str,
        species: str,
        split_config: dict,
        augmentations: Sequence[str | Mapping | Augmentation] | None = None,
        verify_on_init: bool = True,
        target_array: str = "target",
        verify_tables: bool = True,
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
                `regrex.data.augmentations` for the registry of available augmentations.
                A `StochasticShift` entry, if present, always runs first regardless of
                its position in this list — it determines the crop window (falling back
                to a deterministic center crop when absent) that later augmentations
                such as `ReverseComplement` operate on.
            verify_on_init: If True and split_config method is 'orthology', verify index correspondence on init
            verify_tables: Verify sidecar tables registered in the dataset's table inventory
                (presence + SHA-256) once during initialization. Registered tables that are
                missing or stale raise; unregistered legacy tables are read as before.
        """
        # Accept the canonical dataset directory as well as the historical store path.
        store_path = resolve_store_path(zarr_root)
        self.zarr_root = store_path if is_remote(store_path) else Path(store_path)
        self.dataset_dir = rparent(store_path)
        self.split = split
        self.species = species
        self.target_array = target_array
        self.verify_tables = verify_tables

        # Open zarr before splitting: the table inventory lives on the store root and
        # governs how the coords sidecar is resolved and verified.
        self.zarr_group = zarr.open_group(str(self.zarr_root), mode="r")
        self.specie_group = self.zarr_group[species]
        self.inventory: TableInventory = read_inventory(self.zarr_group)
        self._checked_tables: dict[str, str] = {}
        # Every sidecar this dataset actually reads, keyed by kind: (entry-or-None, path,
        # verified). Overridden/unregistered tables are recorded too, so a cache identity
        # cannot ignore mask or row-selection content that came from outside the inventory.
        self._used_tables: dict[TableKind, tuple[TableEntry | None, str, bool]] = {}
        self._table_identity: dict[str, object] | None = None

        # Compute split indices based on configuration
        self.indices = self._compute_split_indices(split_config)

        # Optional per-region specificity filter (applied on top of the base split).
        self._apply_specificity_filter(split_config)

        # Get arrays
        self.sequences = self.specie_group["seq"]
        self.targets = resolve_target_array(self.specie_group, target_array)

        # shift_pad is the flank (bases) stored on each side of the model-input
        # window at build time. Zarr datasets built before stochastic shift was
        # added lack this attr; their stored window was always exactly the
        # model-input width, i.e. shift_pad=0.
        self.shift_pad = int(self.sequences.attrs.get("shift_pad", 0))
        self.input_length = self.sequences.shape[1] - 2 * self.shift_pad

        # Load per-window padding from the coords parquet so __getitem__ can
        # produce a geometric content_mask (and target_mask) without reading the
        # full sequence array. Legacy parquets without target-invalidity columns
        # omit target_mask so training can derive it from content_mask.
        coords_path = self._resolve_table("coords", tables_dir_override=split_config.get("tables_dir"))
        self._padding: np.ndarray | None = None  # (N, 4) int32: [left_pad, right_pad, n_left_inv, n_right_inv]
        self._has_target_invalidity = False
        if path_exists(coords_path):
            _coords = pd.read_parquet(coords_path)
            if len(_coords) != self.sequences.shape[0]:
                msg = (
                    f"[{species}] coords parquet has {len(_coords)} rows but the zarr "
                    f"sequence array has {self.sequences.shape[0]}"
                )
                logger.error(msg)
                raise ValueError(msg)
            if "left_pad" in _coords.columns and "right_pad" in _coords.columns:
                lp = _coords["left_pad"].values.astype(np.int32)
                rp = _coords["right_pad"].values.astype(np.int32)
                target_invalidity_columns = {"tgt_n_left_invalid", "tgt_n_right_invalid"}
                missing_target_invalidity = target_invalidity_columns - set(_coords.columns)
                self._has_target_invalidity = not missing_target_invalidity
                if missing_target_invalidity:
                    logger.warning(
                        "[%s] coords parquet lacks target-invalidity columns %s; "
                        "'target_mask' will be omitted so training derives it from "
                        "'content_mask' (legacy dataset). Rebuild the zarr to store "
                        "explicit target validity.",
                        species,
                        sorted(missing_target_invalidity),
                    )
                nl = (
                    _coords["tgt_n_left_invalid"].values.astype(np.int32)
                    if "tgt_n_left_invalid" in _coords.columns
                    else np.zeros(len(_coords), dtype=np.int32)
                )
                nr = (
                    _coords["tgt_n_right_invalid"].values.astype(np.int32)
                    if "tgt_n_right_invalid" in _coords.columns
                    else np.zeros(len(_coords), dtype=np.int32)
                )
                self._padding = np.stack([lp, rp, nl, nr], axis=1)
            else:
                logger.warning(
                    "[%s] coords parquet lacks 'left_pad'/'right_pad' columns; "
                    "content_mask will be all-valid and 'target_mask' will be omitted "
                    "(legacy dataset). Rebuild the zarr to enable accurate masking.",
                    species,
                )
        else:
            logger.warning(
                "[%s] coords parquet not found at %s; content_mask will be all-valid "
                "and 'target_mask' will be omitted.",
                species,
                coords_path,
            )

        self.augmentations = build_augmentations(augmentations)
        # The stored window may be wider than input_length (shift_pad>0), so a cropper
        # always runs first to select the model-input window. Default to a centered crop
        # when the config requested no cropper (e.g. val/test, or shift-free training).
        if not any(isinstance(aug, Cropper) for aug in self.augmentations):
            self.augmentations.insert(0, CenterCrop())
        for aug in self.augmentations:
            aug.validate(self)

        if "celltype_names" in self.specie_group.attrs:
            self.celltype_names = self.specie_group.attrs["celltype_names"]
        elif "celltype_names" in self.targets.attrs:
            self.celltype_names = self.targets.attrs["celltype_names"]
        else:
            # Fallback: use indices
            logger.warning(f"[{species}] No celltype_names in metadata, using indices")
            n_celltypes = self.targets.shape[2]
            self.celltype_names = [f"celltype_{i}" for i in range(n_celltypes)]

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

        if verify_on_init and split_config.get("method") == "orthology":
            self._verify_index_correspondence()

    @classmethod
    def from_dataset_dir(cls, path: str | Path, species: str, split: str, **kwargs: Any) -> "SingleSpecieDataset":
        """Construct from a dataset directory (or a store path) using the canonical layout.

        Resolves ``path`` to its Zarr store -- either the ``*.zarr`` store itself or a dataset
        directory containing one -- then delegates to the normal constructor. The co-located
        ``tables/`` sidecars are discovered by the existing default resolution
        (``<store>.parent/tables``), so no loading logic is duplicated.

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
                - method: 'chromosome' or 'orthology'
                - For chromosome: train_chroms, val_chroms, test_chroms
                - For orthology: splits_dir (path to precomputed splits)

        Returns:
            List of zarr indices for this split
        """
        split_method = split_config.get("method")

        if split_method == "chromosome":
            return self._split_by_chromosome(split_config)
        elif split_method == "orthology":
            return self._split_by_orthology(split_config)
        else:
            msg = f"split_config.method must be 'chromosome' or 'orthology', got: {split_method}"
            logger.error(msg)
            raise ValueError(msg)

    def _split_by_chromosome(self, split_config: dict) -> list[int]:
        """Split by chromosome (declarative, no preprocessing needed).

        Args:
            split_config: Must contain {split}_chroms for each split.
                Optionally accepts ``tables_dir`` to override the default
                ``zarr_root.parent / "tables"`` location. Useful when multiple
                zarr datasets with different window sizes share the same parent
                directory (e.g. Enformer 196 kbp and Borzoi 524 kbp datasets).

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
        # Load coords — allow explicit override via split_config["tables_dir"]
        coords_path = self._resolve_table("coords", tables_dir_override=split_config.get("tables_dir"))

        if not path_exists(coords_path):
            msg = f"Coords file not found: {coords_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        coords = pd.read_parquet(coords_path)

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
            chr_list = sorted(set(coords["chrom"].unique()) - reserved)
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
        indices = coords[coords["chrom"].isin(chr_list)].index.tolist()

        if len(indices) == 0:
            msg = (
                f"No windows found for split='{self.split}' with chromosomes {chr_list}. "
                f"Available chromosomes: {sorted(coords['chrom'].unique())}"
            )
            logger.error(msg)
            raise ValueError(msg)

        logger.debug(f"[{self.species}] {self.split}: {len(indices)} windows on chromosomes {chr_list}")
        return indices

    def _split_by_orthology(self, split_config: dict) -> list[int]:
        """Load precomputed orthology splits from disk.

        Args:
            split_config: Must contain 'splits_dir' pointing to directory
                         with *_coords.parquet files including 'split' column.

        Returns:
            List of indices for this split
        """
        # Load coords from tables_dir
        splits_dir = split_config.get("splits_dir")
        if splits_dir is None:
            msg = "'splits_dir' must be provided in split_config for orthology-based splitting."
            logger.error(msg)
            raise ValueError(msg)
        coords_path = self._resolve_table("coords", tables_dir_override=splits_dir)

        if not path_exists(coords_path):
            raise FileNotFoundError(f"Coords file not found: {coords_path}")

        # Check if splits have been assigned
        coords = pd.read_parquet(coords_path)
        if "split" not in coords.columns:
            msg = (
                f"No 'split' column in {coords_path}. "
                f"Run: python scripts/assign_orthology_splits.py "
                f"--zarr-root {self.zarr_root} "
                f"--orthology-graph <path> "
                f"--species {' '.join([self.species])} ..."
            )
            logger.error(msg)
            raise ValueError(msg)

        # Filter by split
        split_coords = coords[coords["split"] == self.split]

        if len(split_coords) == 0:
            available_splits = coords["split"].dropna().unique()
            msg = (
                f"No windows found for split='{self.split}' in {coords_path}. "
                f"Available splits: {sorted(available_splits)}"
            )
            logger.error(msg)
            raise ValueError(msg)

        # Use .index which corresponds to zarr indices
        indices = split_coords.index.tolist()

        logger.debug(f"[{self.species}] {self.split}: {len(indices)} windows (orthology-aware)")
        return indices

    def _apply_specificity_filter(self, split_config: dict) -> None:
        """Optionally restrict ``self.indices`` to specific peaks.

        Reads ``split_config["specificity_filter"]`` and, when enabled and the
        current split is listed in ``apply_to``, loads the sidecar parquet and
        intersects the base split indices with rows where ``is_specific`` is
        ``True``.

        Split-config schema::

            specificity_filter:
              enabled: bool              # default false; no-op when false
              table_path: str | null     # default: <zarr_root>.parent/tables/<species>_specificity.parquet
              apply_to: [train, val, test]   # default: all three

        Sidecar id alignment is sample-verified against ``<species>/id`` to
        catch stale/rebuilt zarrs.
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

        if "id" not in self.specie_group:
            msg = (
                f"[{self.species}] specificity_filter requires an 'id' array in the zarr "
                f"(built by zarr_build). Rebuild the zarr or disable the filter."
            )
            logger.error(msg)
            raise ValueError(msg)

        table_path = self._resolve_specificity_table_path(split_config, filt_cfg)
        mask = load_specificity_mask(
            table_path=table_path,
            zarr_id_array=self.specie_group["id"],
            species=self.species,
        )

        before = len(self.indices)
        self.indices = [i for i in self.indices if mask[i]]
        after = len(self.indices)

        if after == 0:
            msg = (
                f"[{self.species}][{self.split}] specificity_filter removed all {before} "
                f"windows. Loosen the threshold or check that {table_path} matches this split."
            )
            logger.error(msg)
            raise ValueError(msg)

        logger.info(
            f"[{self.species}][{self.split}] specificity_filter: {after}/{before} windows kept "
            f"({100.0 * after / max(1, before):.1f}%); sidecar={table_path}"
        )

    def _resolve_specificity_table_path(self, split_config: dict, filt_cfg: dict) -> str:
        """Resolve (and, when registered, verify) the specificity sidecar path."""
        return self._resolve_table(
            "specificity",
            path_override=filt_cfg.get("table_path"),
            tables_dir_override=split_config.get("tables_dir"),
        )

    def _resolve_table(
        self,
        kind: TableKind,
        path_override: str | Path | None = None,
        tables_dir_override: str | Path | None = None,
    ) -> str:
        """Resolve one sidecar table path, verifying it when the dataset registers it.

        Without an explicit override the registered entry decides where the table lives, so
        a dataset whose table was registered as *external* keeps reading it from there
        instead of silently falling back to an unrelated (or absent) canonical file. An
        explicit ``path_override``/``tables_dir_override`` always wins: it is a deliberate
        external-table request, is used as given, and is not checked against the inventory.

        A registered table read from its registered location is checked once (presence +
        digest) and recorded as used, so its content enters cache identities. An
        unregistered table is read on the legacy path with a warning.

        Args:
            kind: ``"coords"`` or ``"specificity"``.
            path_override: Explicit table file (external-table workflow).
            tables_dir_override: Explicit tables directory.

        Returns:
            The resolved table path.

        Raises:
            FileNotFoundError: A registered table is missing.
            ValueError: A registered table's content no longer matches its digest.
        """
        entry = self.inventory.entry_for(self.species, kind)
        has_override = path_override is not None or tables_dir_override is not None
        if path_override is not None:
            path = str(path_override)
        elif tables_dir_override is not None:
            path = resolve_table_path(self.zarr_root, self.species, kind, tables_dir_override)
        elif entry is not None:
            path = entry.resolve(self.dataset_dir)
        else:
            path = resolve_table_path(self.zarr_root, self.species, kind)

        if path in self._checked_tables:
            return path

        registered_here = entry is not None and not (has_override and not rsame(entry.resolve(self.dataset_dir), path))
        if entry is None:
            if not self.inventory.is_empty:
                logger.warning(
                    "[%s] %s table %s is not registered in this dataset's table inventory; "
                    "reading it on the legacy path without integrity checks.",
                    self.species,
                    kind,
                    path,
                )
        elif not registered_here:
            logger.warning(
                "[%s] using %s table %s, which is not the registered %s; "
                "skipping inventory verification for this override.",
                self.species,
                kind,
                path,
                entry.resolve(self.dataset_dir),
            )

        verified = registered_here and self.verify_tables
        if verified and entry is not None:
            verify_entry(entry, self.dataset_dir)
        self._used_tables[kind] = (entry if registered_here else None, path, verified)

        self._checked_tables[path] = path
        return path

    @property
    def table_identity(self) -> dict[str, object]:
        """Content identity of every sidecar table this dataset actually read.

        A registered table read from its registered location with verification enabled
        reuses its registered digest. Every other table that was read — an explicit
        ``tables_dir``/``table_path`` override, an unregistered legacy table, or any table
        read with ``verify_tables=False`` — is digested from disk and marked
        ``verified: False``, so an evaluation cache is never reused when the masks or row
        selection it was built from changed. A table that disappeared is identified as
        absent rather than through a stale digest.

        Paths never enter the identity, so relocating a dataset does not invalidate caches.
        """
        if self._table_identity is None:
            identity: dict[str, object] = {}
            for kind, (entry, path, verified) in sorted(self._used_tables.items()):
                if verified and entry is not None:
                    identity[kind] = entry.identity()
                    continue
                # Either verification was skipped or the table is unregistered/overridden:
                # the registered digest (if any) may not describe what was read, so identify
                # the file that is on disk right now.
                external = entry.external if entry is not None else rrelative(self.dataset_dir, path) is None
                if not path_exists(path):
                    # Reachable when a table is removed after the dataset was built; identify
                    # it as absent rather than raising from a property or reusing a digest.
                    identity[kind] = {"kind": kind, "present": False, "external": external}
                    continue
                sha256, n_rows = table_digest(path)
                identity[kind] = {
                    "kind": kind,
                    "n_rows": n_rows,
                    "sha256": sha256,
                    "external": external,
                    "verified": False,
                    "registered": entry is not None,
                }
            self._table_identity = identity
        return self._table_identity

    def _verify_index_correspondence(self, n_random_checks: int = 20, check_boundaries: bool = True):
        """
        Verify that parquet table indices correspond correctly to zarr array positions when using orthology-based splits.

        Args:
            n_random_checks: Number of random samples to verify
            check_boundaries: If True, always check first and last indices
        """
        logger.info(f"[{self.species}][{self.split}] Verifying index correspondence...")

        coords_path = self._resolve_table("coords")

        if not path_exists(coords_path):
            logger.warning(f"Cannot verify: {coords_path} not found")
            return

        coords = pd.read_parquet(coords_path)

        # Check 1: Index must be sequential 0-based (FAST - just metadata check)
        if not coords.index.equals(pd.RangeIndex(len(coords))):
            logger.error(
                f"[{self.species}] Parquet index is not sequential 0-based! "
                f"Index: min={coords.index.min()}, max={coords.index.max()}, len={len(coords)}"
            )
            raise ValueError(
                f"Parquet index must be sequential 0-based (0 to {len(coords) - 1}) for zarr correspondence. "
                f"Did you forget reset_index(drop=True) when creating this file?"
            )

        # Check 2: Lengths must match
        zarr_len = self.sequences.shape[0]
        coords_len = len(coords)
        if zarr_len != coords_len:
            logger.error(f"[{self.species}] Length mismatch! zarr: {zarr_len}, parquet: {coords_len}")
            raise ValueError("Zarr and parquet lengths don't match!")

        # Check 3: If 'id' exists in zarr, verify samples
        if "id" not in self.specie_group:
            logger.warning(
                f"[{self.species}] No 'id' array in zarr, skipping detailed verification. "
                f"Only verified that indices are sequential and lengths match."
            )
            return

        # Determine which indices to check
        check_indices = set()

        # Always check boundaries if requested
        if check_boundaries and len(self.indices) > 0:
            check_indices.add(self.indices[0])  # First
            check_indices.add(self.indices[-1])  # Last

        # Add random samples
        if len(self.indices) > 2:
            n_random = min(n_random_checks, len(self.indices) - 2)  # -2 for boundaries
            random_dataset_indices = np.random.choice(len(self.indices), size=n_random, replace=False)
            for dataset_idx in random_dataset_indices:
                check_indices.add(self.indices[dataset_idx])

        # Verify each selected index
        for zarr_idx in sorted(check_indices):
            # Bounds check
            if zarr_idx >= len(coords) or zarr_idx >= self.sequences.shape[0]:
                logger.error(
                    f"[{self.species}] Index out of bounds! "
                    f"zarr_idx={zarr_idx}, coords_len={len(coords)}, zarr_len={self.sequences.shape[0]}"
                )
                raise ValueError(f"Index {zarr_idx} out of bounds")

            # ID correspondence check
            zarr_id = self.specie_group["id"][zarr_idx]
            coords_id = coords.iloc[zarr_idx]["id"]

            if zarr_id != coords_id:
                logger.error(
                    f"[{self.species}] ID mismatch at position {zarr_idx}:\n"
                    f"  zarr ID:    '{zarr_id}'\n"
                    f"  parquet ID: '{coords_id}'"
                )
                raise ValueError(
                    "ID mismatch detected - zarr arrays and parquet table are not synchronized! "
                    "This likely means the dataset was created incorrectly."
                )

        logger.debug(
            f"[{self.species}][{self.split}] ✓ Index correspondence verified ({len(check_indices)} positions checked)"
        )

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
        # per-window padding stored in the coords parquet.  The content_mask
        # marks synthetic fill (chromosome-end padding) as False; real genomic
        # bases — including ambiguous N — are True.  The same crop/shift/RC
        # applied to seq must be applied to content_mask.
        L_wide = stored_seq.shape[0]
        T = target.shape[0]

        if self._padding is not None:
            left_pad, right_pad, n_left_inv, n_right_inv = (
                int(self._padding[zarr_idx, 0]),
                int(self._padding[zarr_idx, 1]),
                int(self._padding[zarr_idx, 2]),
                int(self._padding[zarr_idx, 3]),
            )
        else:
            left_pad = right_pad = n_left_inv = n_right_inv = 0

        # content_mask over the full stored L_wide window.
        # Padding from chromosome ends falls at [shift_pad, shift_pad + left_pad) on
        # the left and [shift_pad + input_length - right_pad, shift_pad + input_length)
        # on the right. At contig boundaries, the shift_pad flanks can also contain
        # synthetic fill, but wide-window padding is not stored separately, so those
        # positions are currently treated as real. Storing wide_left_pad/wide_right_pad
        # would close this gap.
        content_mask = torch.ones(L_wide, dtype=torch.bool)
        if left_pad > 0:
            content_mask[self.shift_pad : self.shift_pad + left_pad] = False
        if right_pad > 0:
            content_mask[self.shift_pad + self.input_length - right_pad : self.shift_pad + self.input_length] = False

        sample: dict[str, Any] = {
            "seq": stored_seq,
            "target": target,
            "content_mask": content_mask,
            "index": zarr_idx,
            "reverse_complemented": False,
            "shift": 0,
        }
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
        verify_tables: bool = True,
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
                zarr_root=self.zarr_root,
                split=split,
                species=species,
                split_config=split_config,
                target_array=target_array,
                augmentations=augmentations,
                verify_tables=verify_tables,
            )

            self.datasets[species] = dataset
            self.dataset_sizes[species] = len(dataset)
            self.celltype_names[species] = dataset.celltype_names

        # Determine epoch length
        if samples_per_specie is None:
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
