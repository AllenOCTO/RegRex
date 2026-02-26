"""Utilities to create deterministic synthetic datasets for model tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from pyfaidx import Fasta
from zarr.codecs import Blosc

from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import seq_to_indices

logger = setup_logger(__name__)

DEFAULT_SPLITS = {
    "train": ["chr20"],
    "val": ["chr21"],
    "test": ["chr22"],
}


def _build_coords(
    *,
    split_chroms: dict[str, list[str]],
    n_regions_per_split: int,
    sequence_length: int,
    spacing: int,
) -> pd.DataFrame:
    """Build deterministic region table with train/val/test labels."""
    records: list[dict] = []
    for split_name in ["train", "val", "test"]:
        chroms = split_chroms[split_name]
        for region_idx in range(n_regions_per_split):
            chrom = chroms[region_idx % len(chroms)]
            start = region_idx * spacing
            end = start + sequence_length
            records.append(
                {
                    "chrom": chrom,
                    "start": int(start),
                    "end": int(end),
                    "id": f"{chrom}_{start}_{end}",
                    "left_pad": 0,
                    "right_pad": 0,
                    "split": split_name,
                }
            )
    return pd.DataFrame.from_records(records)


def _write_split_config_file(path: Path, split_chroms: dict[str, list[str]]) -> None:
    """Write split config next to generated dataset for easy copy-paste into Hydra runs."""
    lines = [
        "method: chromosome",
        f"train_chroms: [{', '.join(split_chroms['train'])}]",
        f"val_chroms: [{', '.join(split_chroms['val'])}]",
        f"test_chroms: [{', '.join(split_chroms['test'])}]",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def create_synthetic_single_species_dataset(
    *,
    dataset_dir: Path,
    species: str,
    sequence_length: int,
    output_bins: int,
    n_targets: int,
    n_regions_per_split: int = 32,
    split_chroms: dict[str, list[str]] | None = None,
    seed: int = 42,
    fasta_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Path | int]:
    """
    Create a deterministic single-species zarr dataset compatible with SingleSpecieDataset.

    Output layout:
      - ``{dataset_dir}/dataset.zarr/{species}/{seq,target,id}``
      - ``{dataset_dir}/tables/{species}_coords.parquet``
      - ``{dataset_dir}/split_config.yaml``
    """
    if output_bins <= 0:
        raise ValueError(f"output_bins must be positive, got {output_bins}")
    if n_targets <= 0:
        raise ValueError(f"n_targets must be positive, got {n_targets}")
    if sequence_length <= 0:
        raise ValueError(f"sequence_length must be positive, got {sequence_length}")
    if n_regions_per_split <= 0:
        raise ValueError(f"n_regions_per_split must be positive, got {n_regions_per_split}")

    split_chroms = split_chroms or DEFAULT_SPLITS
    for split_name in ["train", "val", "test"]:
        if split_name not in split_chroms or len(split_chroms[split_name]) == 0:
            raise ValueError(f"split_chroms must include non-empty list for '{split_name}'")

    zarr_root = dataset_dir / "dataset.zarr"
    tables_dir = dataset_dir / "tables"
    split_cfg_path = dataset_dir / "split_config.yaml"

    if dataset_dir.exists() and not overwrite:
        raise FileExistsError(f"Dataset directory already exists: {dataset_dir}. Pass overwrite=True to replace it.")

    if dataset_dir.exists() and overwrite:
        import shutil

        shutil.rmtree(dataset_dir)

    dataset_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    spacing = max(sequence_length, 4_096)

    coords = _build_coords(
        split_chroms=split_chroms,
        n_regions_per_split=n_regions_per_split,
        sequence_length=sequence_length,
        spacing=spacing,
    )
    n_samples = len(coords)

    logger.info(
        "Creating synthetic dataset at %s (species=%s, N=%d, L=%d, bins=%d, targets=%d)",
        dataset_dir,
        species,
        n_samples,
        sequence_length,
        output_bins,
        n_targets,
    )

    sequences = np.zeros((n_samples, sequence_length), dtype=np.int8)

    fasta = Fasta(str(fasta_path)) if fasta_path is not None else None
    try:
        if fasta is None:
            sequences = rng.integers(0, 4, size=(n_samples, sequence_length), dtype=np.int8)
        else:
            for idx, row in coords.iterrows():
                chrom = row["chrom"]
                start = int(row["start"])
                end = int(row["end"])
                if chrom not in fasta:
                    raise ValueError(f"Chromosome '{chrom}' not found in FASTA: {fasta_path}")
                chrom_len = len(fasta[chrom])
                if end > chrom_len:
                    raise ValueError(
                        f"Region {chrom}:{start}-{end} exceeds FASTA chromosome length {chrom_len}. "
                        "Increase chromosome length or reduce sequence_length/n_regions_per_split."
                    )
                seq = str(fasta[chrom][start:end].seq)
                if len(seq) != sequence_length:
                    raise ValueError(
                        f"Unexpected sequence length for {chrom}:{start}-{end}. "
                        f"Expected {sequence_length}, got {len(seq)}"
                    )
                seq_indices = seq_to_indices(seq)
                if np.any(seq_indices < 0):
                    raise ValueError(
                        f"Found non-ACGT bases in region {chrom}:{start}-{end}. "
                        "Use a FASTA with A/C/G/T-only sequence for this synthetic test dataset."
                    )
                sequences[idx] = seq_indices.astype(np.int8, copy=False)
    finally:
        if fasta is not None:
            fasta.close()

    targets = rng.gamma(shape=2.0, scale=1.0, size=(n_samples, output_bins, n_targets)).astype(np.float32)

    root = zarr.open_group(str(zarr_root), mode="w")
    group = root.require_group(species)
    comp = Blosc(cname="zstd", clevel=5, shuffle=2)

    sample_chunk = min(16, n_samples)
    group.create_array(
        "seq",
        data=sequences,
        chunks=(sample_chunk, sequence_length),
        dtype="int8",
        compressor=comp,
    )
    target_array = group.create_array(
        "target",
        data=targets,
        chunks=(sample_chunk, output_bins, n_targets),
        dtype="float32",
        compressor=comp,
    )

    target_names = [f"target_{idx}" for idx in range(n_targets)]
    group.attrs["celltype_names"] = target_names
    group.attrs["n_celltypes"] = n_targets
    target_array.attrs["celltype_names"] = target_names
    target_array.attrs["n_celltypes"] = n_targets

    id_values = coords["id"].tolist()
    id_width = max(len(x) for x in id_values)
    id_arr = group.create_array(
        "id",
        shape=(n_samples,),
        chunks=(sample_chunk,),
        dtype=f"U{id_width}",
        compressor=comp,
    )
    id_arr[:] = np.array(id_values, dtype=f"U{id_width}")

    coords.to_parquet(tables_dir / f"{species}_coords.parquet", index=False)
    _write_split_config_file(split_cfg_path, split_chroms)

    return {
        "dataset_dir": dataset_dir,
        "zarr_root": zarr_root,
        "tables_dir": tables_dir,
        "n_samples": n_samples,
        "sequence_length": sequence_length,
        "output_bins": output_bins,
        "n_targets": n_targets,
    }
