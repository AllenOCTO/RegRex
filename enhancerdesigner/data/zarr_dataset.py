"""
Multi-mode datasets for single and multi-species Enformer training.
"""

import pickle
from pathlib import Path

import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


# ==============================================================================
# Helper functions
# ==============================================================================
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
            raise ValueError(f"No celltype_names metadata found for {species}")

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


# ==============================================================================
# MODE 1: Single Species Dataset (with similarity)
# ==============================================================================
# this is used to either train the single species baseline
class SingleSpecieDataset(Dataset):
    """
    Single-species dataset with cross-species similarity weights.

    Use for: Training single-species baselines or when you want similarity
    weights for cross-species prediction.
    """

    def __init__(
        self,
        zarr_root: Path,
        index_dir: Path,
        split: str,
        species: str,
    ):
        self.zarr_root = Path(zarr_root)
        self.index_dir = Path(index_dir)
        self.split = split
        self.species = species

        # Load splits
        splits_path = self.index_dir / "splits.pkl"
        with open(splits_path, "rb") as f:
            splits = pickle.load(f)

        self.indices = splits[split][species]

        # Open zarr
        self.zarr_group = zarr.open(str(self.zarr_root), mode="r")
        self.specie_group = self.zarr_group[species]

        # Get arrays
        self.sequences = self.specie_group["seq"]
        self.targets = self.specie_group["target"]
        self.masks = self.specie_group["mask"]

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

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        zarr_idx = self.indices[idx]

        # Load data
        if self.sequences.dtype == np.uint8:
            # Indices mode - convert to int64 for embedding lookup
            seq = torch.from_numpy(self.sequences[zarr_idx].astype(np.int64))
        else:
            # One-hot mode - keep as float32
            seq = torch.from_numpy(self.sequences[zarr_idx])

        target = torch.from_numpy(self.targets[zarr_idx])
        mask = torch.from_numpy(self.masks[zarr_idx])

        item = {
            "seq": seq,
            "target": target,
            "mask": mask,
            "index": zarr_idx,
            "species": self.species,
        }

        # Add similarity if available
        if self.has_similarity:
            similarity = torch.from_numpy(self.similarity[zarr_idx])
            item["similarity"] = similarity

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
        index_dir: Path,
        split: str,
        species_list: list[str],
        samples_per_specie: int | None = None,
        seed: int = 42,  # necessary for DDP to have same indices across ranks
        epoch: int = 0,  # epoch number to offset random seed
    ):
        """
        Args:
            zarr_root: Path to zarr root
            index_dir: Path to index directory with splits
            split: 'train', 'val', or 'test'
            species_list: List of species to include
            samples_per_specie: Number of samples per species per epoch.
                              If None, uses the smallest dataset size.
        """
        self.zarr_root = Path(zarr_root)
        self.index_dir = Path(index_dir)
        self.split = split
        self.species_list = species_list

        # Create a SingleSpecieDataset for each species
        self.datasets = {}
        self.dataset_sizes = {}
        self.celltype_names = {}

        for species in species_list:
            dataset = SingleSpecieDataset(
                zarr_root=zarr_root,
                index_dir=index_dir,
                split=split,
                species=species,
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
        logger.info(f"[{split}] Multi-species random dataset:")
        for species in species_list:
            logger.info(f"  {species}: {self.dataset_sizes[species]:,} samples")
        logger.info(f"  Epoch length: {self.samples_per_specie:,} samples per species")

        # Pre-generate random indices for each species (refreshed each epoch)
        self.seed = seed
        self.epoch = epoch
        self._refresh_indices()

    def _refresh_indices(self):
        """Generate new random sampling indices for each species."""
        rng = np.random.RandomState(self.seed + self.epoch)
        self.sampling_indices = {}

        for species in self.species_list:
            # Sample with replacement if needed (when samples_per_specie > dataset size)
            indices = rng.choice(
                self.dataset_sizes[species],
                size=self.samples_per_specie,
                replace=(self.samples_per_specie > self.dataset_sizes[species]),
            )
            self.sampling_indices[species] = indices

    def set_epoch(self, epoch: int):
        """This needs to be called at the start of each epoch to refresh indices."""
        self.epoch = epoch
        self._refresh_indices()

    def __len__(self):
        """Length is samples_per_specie (not total across all species)."""
        return self.samples_per_specie

    def __getitem__(self, idx):
        """
        Returns bundled batch: one sample from each species.

        Returns:
            dict: {specie1: {seq, target, mask, ...}, specie2: {...}, ...}
        """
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


# ==============================================================================
# Collate functions
# ==============================================================================
def collate_multispecie_random(batch_list):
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
            specie1: {seq: (B,L), target: (B,D,C), mask: (B,D,C), ...},
            specie2: {seq: (B,L), target: (B,D,C), mask: (B,D,C), ...},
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
            if key in ["species", "index"]:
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


# ==============================================================================
# DataLoader Factory Functions
# ==============================================================================
def create_single_specie_dataloader(
    zarr_root: Path,
    index_dir: Path,
    split: str,
    species: str,
    batch_size: int,
    num_workers: int = 4,
    shuffle: bool = True,
    ddp: bool = False,
    rank: int = 0,
    world_size: int = 1,
    drop_last: bool = False,
    pin_memory: bool = True,
):
    """Create single-species dataloader."""
    dataset = SingleSpecieDataset(
        zarr_root=zarr_root,
        index_dir=index_dir,
        split=split,
        species=species,
    )

    sampler = None
    if ddp:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=(shuffle and split == "train"),
            drop_last=drop_last,
        )
        shuffle = False

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )

    loader.species = species
    loader.similarity_species = dataset.similarity_species
    loader.celltype_names = dataset.celltype_names

    return loader


def create_multispecie_random_dataloader(
    zarr_root: Path,
    index_dir: Path,
    split: str,
    species_list: list[str],
    batch_size: int,
    samples_per_specie: int | None = None,
    num_workers: int = 4,
    shuffle: bool = True,
    ddp: bool = False,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 42,
    pin_memory: bool = True,
    drop_last: bool = False,
):
    """
    Create multi-species random dataloader.

    Args:
        samples_per_specie: Number of samples per species per epoch.
                          If None, uses smallest dataset size.
        Other args same as single-species loader.

    Returns:
        DataLoader that yields bundled batches:
        {
            specie1: {seq: (B,L), target: (B,D,C), ...},
            specie2: {seq: (B,L), target: (B,D,C), ...},
            ...
        }
    """
    dataset = MultiSpecieRandomDataset(
        zarr_root=zarr_root,
        index_dir=index_dir,
        split=split,
        species_list=species_list,
        samples_per_specie=samples_per_specie,
        seed=seed,
    )

    sampler = None
    if ddp:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=(shuffle and split == "train"),
            drop_last=drop_last,
            seed=seed,
        )
        shuffle = False

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        collate_fn=collate_multispecie_random,  # Custom collate!
    )

    # Attach metadata
    loader.species_list = species_list
    loader.dataset_sizes = dataset.dataset_sizes
    loader.celltype_names = dataset.celltype_names

    return loader
