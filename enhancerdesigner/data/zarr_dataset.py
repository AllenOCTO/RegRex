"""
Single-species DataLoader for Enformer training.
Supports DDP with proper splitting across GPUs.
"""

from pathlib import Path
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import zarr


class OrthologyZarrDataset(Dataset):
    """
    Mode 1: Single-species training dataset.

    Returns sequences as int64 indices for Enformer.
    """

    def __init__(
        self,
        zarr_root: Path,
        index_dir: Path,
        split: str,  # 'train', 'val', 'test'
        species: str,  # e.g., 'Homo_sapiens'
    ):
        self.zarr_root = Path(zarr_root)
        self.index_dir = Path(index_dir)
        self.split = split
        self.species = species

        # Load splits
        splits_path = self.index_dir / "splits.pkl"
        with open(splits_path, "rb") as f:
            splits = pickle.load(f)

        # Get indices for this species and split
        self.indices = splits[split][species]

        # Open zarr in read-only mode
        self.zarr_group = zarr.open(str(self.zarr_root), mode="r")
        self.species_group = self.zarr_group[species]

        # Get arrays
        self.sequences = self.species_group["seq"]
        self.targets = self.species_group["target"]
        self.masks = self.species_group["mask"]

        print(f"[{species}] {split}: {len(self.indices)} samples")
        print(f"  seq shape: {self.sequences.shape}, dtype: {self.sequences.dtype}")
        print(f"  target shape: {self.targets.shape}")
        print(f"  mask shape: {self.masks.shape}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        """
        Returns:
            dict with keys:
                'seq': [L] int64 (enformer expects this)
                'target': [T, F] float32
                'mask': [T, F] float32
                'index': int (original zarr index)
        """
        # Map dataset index to zarr index
        zarr_idx = self.indices[idx]

        # Load from zarr (efficient chunk-aware reading)
        seq = self.sequences[zarr_idx]  # [L] uint8
        target = self.targets[zarr_idx]  # [T, F] float32
        mask = self.masks[zarr_idx]  # [T, F] float32

        # Convert sequence to int64 (enformer expects this)
        seq = torch.from_numpy(seq.astype(np.int64))
        target = torch.from_numpy(target)
        mask = torch.from_numpy(mask)

        return {
            "seq": seq,
            "target": target,
            "mask": mask,
            "index": zarr_idx,
        }


def create_dataloader(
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
):
    """
    Create DataLoader with optional DDP support.

    Args:
        zarr_root: Path to zarr dataset
        index_dir: Path to index directory with splits.pkl
        split: 'train', 'val', or 'test'
        species: Species name (e.g., 'Homo_sapiens')
        batch_size: Batch size PER GPU
        num_workers: Number of dataloader workers
        shuffle: Whether to shuffle (ignored if ddp=True)
        ddp: Whether to use DistributedSampler for DDP
        rank: GPU rank (for DDP)
        world_size: Total number of GPUs (for DDP)

    Returns:
        DataLoader
    """
    dataset = OrthologyZarrDataset(
        zarr_root=zarr_root,
        index_dir=index_dir,
        split=split,
        species=species,
    )

    # Use DistributedSampler for DDP
    sampler = None
    if ddp:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=(shuffle and split == "train"),
            drop_last=True,  # Important for DDP to avoid hangs
        )
        shuffle = False  # Sampler handles shuffling

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,  # Faster CPU->GPU transfer
        persistent_workers=(num_workers > 0),  # Keep workers alive between epochs
    )

    return loader
