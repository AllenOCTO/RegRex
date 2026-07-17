"""
Multi-mode datasets for single and multi-species Enformer training.
"""

from collections.abc import Sequence
from enum import Flag, auto
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import zarr
from torch.utils.data import Dataset, Sampler

from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import reverse_complement

logger = setup_logger(__name__)


class AugmentationType(Flag):
    """Bitmask of augmentations to apply. Combine with `|`, e.g. ``SHIFT | REVERSE_COMPLEMENT``."""

    NONE = 0
    SHIFT = auto()
    REVERSE_COMPLEMENT = auto()


def parse_augmentation_type(augment: "AugmentationType | str | Sequence[str]") -> AugmentationType:
    """Normalize a config-friendly value into an `AugmentationType` bitmask.

    Hydra/YAML has no native `Flag` type, so configs express augmentations as a member
    name or list of member names (e.g. ``"shift"`` or ``["shift", "reverse_complement"]``,
    case-insensitive) rather than the enum itself.

    Args:
        augment: An `AugmentationType` (returned as-is), a single member name, or a
            sequence of member names.

    Returns:
        The combined `AugmentationType` bitmask.
    """
    if isinstance(augment, AugmentationType):
        return augment

    names = [augment] if isinstance(augment, str) else list(augment)
    result = AugmentationType.NONE
    for name in names:
        try:
            result |= AugmentationType[name.upper()]
        except KeyError as e:
            valid = [member.name for member in AugmentationType if member != AugmentationType.NONE]
            msg = f"Unknown augmentation type {name!r}; valid options: {valid}"
            logger.error(msg)
            raise ValueError(msg) from e
    return result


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

    # Process-wide max_shift, shared by every augmented instance of this class.
    # Set by the first augmented SingleSpecieDataset constructed in this process;
    # every later augmented instance must request the same value, so that
    # train/val/test (and multi-species) datasets can't silently drift onto
    # different shift budgets within one run. None until first set. Must be
    # mutated via the class object (SingleSpecieDataset.process_max_shift = ...),
    # never via `self.process_max_shift = ...`, which would shadow it with an
    # instance attribute.
    process_max_shift: int | None = None

    def __init__(
        self,
        zarr_root: Path,
        split: str,
        species: str,
        split_config: dict,
        augment: AugmentationType = AugmentationType.NONE,
        max_shift: int = 3,
        p_no_shift: float = 0.25,
        verify_on_init: bool = True,
    ):
        """
        Args:
            zarr_root: Path to zarr root
            split: 'train', 'val', or 'test'
            species: Species name
            split_config: Split configuration (see _compute_split_indices)
            augment: Bitmask of augmentations to apply, e.g.
                ``AugmentationType.SHIFT | AugmentationType.REVERSE_COMPLEMENT``.
                ``AugmentationType.SHIFT`` enables stochastic-shift cropping;
                ``AugmentationType.REVERSE_COMPLEMENT`` enables reverse-complement
                augmentation. Each can be enabled independently.
            max_shift: Maximum crop offset (bases) sampled when AugmentationType.SHIFT
                is set. Must be >= 0 and <= the `shift_pad` stored on the zarr "seq"
                array at build time (regrex.data.zarr_build), unless shift_pad=0, in
                which case shift augmentation is disabled with a warning rather than
                raising. When enabled with a positive effective max_shift, this is also
                enforced to be identical across every shift-augmented SingleSpecieDataset
                built in this process (see `process_max_shift` class attribute).
            p_no_shift: Probability (in [0, 1]) of drawing shift=0 (favored over nonzero
                offsets) when AugmentationType.SHIFT is set.
            verify_on_init: If True and split_config method is 'orthology', verify index correspondence on init
        """
        self.zarr_root = Path(zarr_root)
        self.split = split
        self.species = species
        self.augment = augment
        self.p_no_shift = p_no_shift

        # Compute split indices based on configuration
        self.indices = self._compute_split_indices(split_config)

        # Open zarr
        self.zarr_group = zarr.open(str(self.zarr_root), mode="r")
        self.specie_group = self.zarr_group[species]

        # Get arrays
        self.sequences = self.specie_group["seq"]
        self.targets = self.specie_group["target"]

        # shift_pad is the flank (bases) stored on each side of the model-input
        # window at build time. Zarr datasets built before stochastic shift was
        # added lack this attr; their stored window was always exactly the
        # model-input width, i.e. shift_pad=0.
        self.shift_pad = int(self.sequences.attrs.get("shift_pad", 0))
        if AugmentationType.SHIFT in augment:
            if max_shift < 0:
                msg = f"[{species}] max_shift={max_shift} must be >= 0"
                logger.error(msg)
                raise ValueError(msg)
            if not (0.0 <= p_no_shift <= 1.0):
                msg = f"[{species}] p_no_shift={p_no_shift} must be in [0, 1]"
                logger.error(msg)
                raise ValueError(msg)

            if max_shift > self.shift_pad:
                if self.shift_pad == 0:
                    logger.warning(
                        f"[{species}] Requested max_shift={max_shift} but stored shift_pad=0; "
                        "disabling shift augmentation (max_shift=0). Rebuild the zarr dataset with shift_pad>0 "
                        "to enable stochastic shifting."
                    )
                    max_shift = 0
                else:
                    msg = (
                        f"[{species}] max_shift={max_shift} exceeds stored shift_pad={self.shift_pad}; "
                        "rebuild the zarr dataset with a larger shift_pad to use this max_shift"
                    )
                    logger.error(msg)
                    raise ValueError(msg)

            if max_shift > 0:
                if SingleSpecieDataset.process_max_shift is None:
                    SingleSpecieDataset.process_max_shift = max_shift
                    logger.info(f"[{species}] Setting process-wide SingleSpecieDataset.process_max_shift={max_shift}")
                elif SingleSpecieDataset.process_max_shift != max_shift:
                    msg = (
                        f"[{species}] max_shift={max_shift} conflicts with max_shift="
                        f"{SingleSpecieDataset.process_max_shift} already set by an earlier shift-augmented "
                        "SingleSpecieDataset in this process; all shift-augmented datasets in a run "
                        "must share the same max_shift"
                    )
                    logger.error(msg)
                    raise ValueError(msg)
        self.max_shift = max_shift
        self.input_length = self.sequences.shape[1] - 2 * self.shift_pad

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

        Returns:
            List of indices for windows on specified chromosomes
        """
        # Load coords — allow explicit override via split_config["tables_dir"]
        tables_dir_override = split_config.get("tables_dir")
        if tables_dir_override is not None:
            tables_dir = Path(tables_dir_override)
        else:
            tables_dir = self.zarr_root.parent / "tables"
        coords_path = tables_dir / f"{self.species}_coords.parquet"

        if not coords_path.exists():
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

        # An explicit empty list means "no windows for this split" (e.g. train on all data,
        # skip validation/test). This is distinct from a missing key, which is still an error.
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
        if not isinstance(splits_dir, Path):
            splits_dir = Path(splits_dir)
        coords_path = splits_dir / f"{self.species}_coords.parquet"

        if not coords_path.exists():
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

    def _verify_index_correspondence(self, n_random_checks: int = 20, check_boundaries: bool = True):
        """
        Verify that parquet table indices correspond correctly to zarr array positions when using orthology-based splits.

        Args:
            n_random_checks: Number of random samples to verify
            check_boundaries: If True, always check first and last indices
        """
        logger.info(f"[{self.species}][{self.split}] Verifying index correspondence...")

        tables_dir = self.zarr_root.parent / "tables"
        coords_path = tables_dir / f"{self.species}_coords.parquet"

        if not coords_path.exists():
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

    def __len__(self):
        return len(self.indices)

    def _sample_shift(self) -> int:
        """Draw a crop shift favoring 0; nonzero offsets are otherwise uniform."""
        if self.max_shift == 0 or torch.rand(1).item() < self.p_no_shift:
            return 0
        offset = int(torch.randint(1, self.max_shift + 1, (1,)).item())
        return offset if torch.rand(1).item() < 0.5 else -offset

    def __getitem__(self, idx):
        zarr_idx = self.indices[idx]

        # Load the full stored window: [input_length + 2 * shift_pad].
        if self.sequences.dtype == np.uint8 or self.sequences.dtype == np.int8:
            # Indices mode - convert to int64 for embedding lookup
            stored_seq = torch.from_numpy(self.sequences[zarr_idx].astype(np.int64))
        else:
            # One-hot mode - keep as float32
            stored_seq = torch.from_numpy(self.sequences[zarr_idx])

        target = torch.from_numpy(self.targets[zarr_idx])

        # Crop the input_length-wide view at a shifted offset. Every base is real
        # sequence (or the existing chromosome-end pad fill from build), never
        # zero-padded. Target is not shifted.
        shift = self._sample_shift() if (AugmentationType.SHIFT in self.augment and self.shift_pad > 0) else 0
        crop_start = self.shift_pad + shift
        seq = stored_seq[crop_start : crop_start + self.input_length]

        # Random reverse complement augmentation, gated independently of shift.
        reverse_complemented = False
        if AugmentationType.REVERSE_COMPLEMENT in self.augment and torch.rand(1).item() < 0.5:
            reverse_complemented = True
            seq = reverse_complement(seq)
            # Flip target bin axis to match strand
            target = target.flip(0)

        item = {
            "seq": seq,
            "target": target,
            "index": zarr_idx,
            "reverse_complemented": reverse_complemented,
            "shift": shift,
        }

        # Add similarity if available
        if self.has_similarity:
            similarity = torch.from_numpy(self.similarity[zarr_idx])
            item["similarity"] = similarity
            item["similarity_species"] = self.similarity_species

        return item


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
        zarr_root: Path,
        split: str,
        species_list: list[str],
        split_config: dict,
        samples_per_specie: int | None = None,
        seed: int = 42,
        augment: AugmentationType = AugmentationType.NONE,
        max_shift: int = 3,
        p_no_shift: float = 0.25,
    ):
        """
        Args:
            zarr_root: Path to zarr root
            split: 'train', 'val', or 'test'
            species_list: List of species to include
            split_config: Split configuration (passed to SingleSpecieDataset)
            samples_per_specie: Number of samples per species per epoch.
                              If None, uses the smallest dataset size.
            seed: Random seed for epoch sampling
            augment: Forwarded to each per-species SingleSpecieDataset (see its docstring).
            max_shift: Forwarded to each per-species SingleSpecieDataset (see its docstring).
            p_no_shift: Forwarded to each per-species SingleSpecieDataset (see its docstring).
        """
        self.zarr_root = Path(zarr_root)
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
                zarr_root=zarr_root,
                split=split,
                species=species,
                split_config=split_config,
                augment=augment,
                max_shift=max_shift,
                p_no_shift=p_no_shift,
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
            specie1: {seq: (B,L), target: (B,D,C), ...},
            specie2: {seq: (B,L), target: (B,D,C), ...},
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
