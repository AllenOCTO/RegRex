"""Sequence input loading for inference and interpretation entry points.

Public loaders shared by ``regrex/inference.py`` and ``regrex/interpret.py``.
Each loader reads one of the supported inference input sources (tabular
sequence tables, FASTA, zarr genome windows, synthetic sequences) and
:func:`load_seq_data` dispatches on the ``data`` sub-config to return a single
:class:`~regrex.data.sequence_data.SequenceData` container.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from regrex.data.sequence_data import SequenceData
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def load_sequences_from_tabular(cfg_data: DictConfig) -> pd.DataFrame:
    """Read a TSV/CSV file and validate the sequence column exists.

    Args:
        cfg_data: The ``data`` sub-config (from ``conf/data/inference/*.yaml``).

    Returns:
        DataFrame with at least the sequence column present.

    Raises:
        ValueError: If the sequence column is missing from the file.
    """
    df = pd.read_csv(cfg_data.file_path, sep=cfg_data.separator)
    if cfg_data.max_sequences is not None:
        df = df.head(cfg_data.max_sequences)

    seq_col = cfg_data.sequence_column
    if seq_col not in df.columns:
        msg = f"Column {seq_col!r} not found in {cfg_data.file_path}. Available columns: {list(df.columns)}"
        logger.error(msg)
        raise ValueError(msg)

    df = df.dropna(subset=[seq_col]).reset_index(drop=True)
    logger.info(f"Loaded {len(df)} sequences from {cfg_data.file_path}")
    return df


def load_sequences_from_fasta(cfg_data: DictConfig) -> tuple[list[str], pd.DataFrame]:
    """Read sequences and record IDs from a FASTA file.

    Args:
        cfg_data: The ``data`` sub-config (``conf/data/inference/fasta.yaml``).

    Returns:
        Tuple of (sequences, metadata) where sequences is a list of uppercase
        DNA strings and metadata is a DataFrame with ``sequence_id`` and
        ``sequence`` columns.

    Raises:
        FileNotFoundError: If the FASTA file does not exist.
        ValueError: If the file contains no valid sequences.
    """
    from Bio import SeqIO

    file_path = Path(cfg_data.file_path)
    if not file_path.exists():
        msg = f"FASTA file not found: {file_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    max_sequences = cfg_data.get("max_sequences")
    sequences: list[str] = []
    sequence_ids: list[str] = []

    with open(file_path) as fh:
        for record in SeqIO.parse(fh, "fasta"):
            sequences.append(str(record.seq).upper())
            sequence_ids.append(record.id)
            if max_sequences is not None and len(sequences) >= max_sequences:
                break

    if not sequences:
        msg = f"No sequences found in FASTA file: {file_path}"
        logger.error(msg)
        raise ValueError(msg)

    lengths = {len(s) for s in sequences}
    if len(lengths) > 1:
        logger.warning("FASTA sequences have different lengths: %s — will be padded to model.input_length", lengths)

    meta = pd.DataFrame({"sequence_id": sequence_ids, "sequence": sequences})
    logger.info("Loaded %d sequences from %s", len(sequences), file_path)
    return sequences, meta


def load_sequences_from_zarr(cfg_data: DictConfig) -> tuple[torch.Tensor, pd.DataFrame]:
    """Load pre-built full-length genome windows from a zarr dataset.

    Args:
        cfg_data: The ``data`` sub-config (``conf/data/inference/zarr.yaml``).

    Returns:
        Tuple of integer-encoded sequences (N, L) and metadata DataFrame.
    """
    from pathlib import Path as _Path

    from regrex.data.zarr_dataset import SingleSpecieDataset

    split = cfg_data.get("split", "test")
    species = cfg_data.get("species", "Homo_sapiens")
    max_sequences = cfg_data.get("max_sequences")

    chroms_key = f"{split}_chroms"
    chroms = list(cfg_data.get(chroms_key, []))
    if not chroms:
        raise ValueError(
            f"No chromosomes specified for split '{split}'. "
            f"Set data.{chroms_key}=[chr1,chr3,chr6] (or use data=inference/zarr)."
        )

    split_config = {"method": "chromosome", chroms_key: chroms}

    dataset = SingleSpecieDataset(
        zarr_root=cfg_data.zarr_root,
        split=split,
        species=species,
        split_config=split_config,
        verify_on_init=False,
    )

    rng = np.random.default_rng(cfg_data.get("seed", 42))
    rng.shuffle(dataset.indices)

    if max_sequences is not None:
        dataset.indices = dataset.indices[: int(max_sequences)]

    logger.info(f"Loading {len(dataset)} sequences from zarr (split={split}, chroms={chroms})")

    sequences = torch.stack(
        [dataset[i]["seq"] for i in tqdm(range(len(dataset)), desc="Loading sequences", unit="seq")]
    )

    tables_dir = _Path(cfg_data.zarr_root).parent / "tables"
    coords_path = tables_dir / f"{species}_coords.parquet"
    if coords_path.exists():
        coords_df = pd.read_parquet(coords_path)
        meta = coords_df.iloc[dataset.indices].reset_index(drop=True)
    else:
        meta = pd.DataFrame({"zarr_index": dataset.indices})

    return sequences, meta


def load_sequences_from_synthetic(cfg_data: DictConfig, target_length: int) -> tuple[torch.Tensor, pd.DataFrame]:
    """Generate synthetic sequences with embedded motifs.

    Args:
        cfg_data: The ``data`` sub-config (``conf/data/inference/synthetic.yaml``).
        target_length: Length of sequences to generate (typically model.input_length).

    Returns:
        Tuple of integer-encoded sequences (N, L) and metadata DataFrame.
    """
    from regrex.data.synthetic import generate_synthetic_sequence
    from regrex.utils.sequence_encoding import seq_to_indices

    n_sequences = cfg_data.get("n_sequences", 1)
    motifs = cfg_data.get("motifs", None)
    background = cfg_data.get("background", "random")
    seed = cfg_data.get("seed", 42)

    logger.info(f"Generating {n_sequences} synthetic sequences of length {target_length}")
    if motifs:
        logger.info(f"Embedding motifs: {list(motifs.keys())}")

    sequences_list = []
    for i in range(n_sequences):
        seq_seed = seed + i if seed is not None else None
        seq = generate_synthetic_sequence(
            length=target_length, motifs=motifs, background=background, random_seed=seq_seed
        )
        seq_indices = torch.from_numpy(seq_to_indices(seq)).long()
        sequences_list.append(seq_indices)

    sequences = torch.stack(sequences_list)

    meta_dict: dict[str, Any] = {"sequence_index": list(range(n_sequences))}
    if motifs:
        meta_dict["motifs"] = [",".join(motifs.keys())] * n_sequences
    meta = pd.DataFrame(meta_dict)

    logger.info(f"Generated {len(sequences)} synthetic sequences, shape {sequences.shape}")
    return sequences, meta


def load_seq_data(cfg: DictConfig, model: BaseModel) -> SequenceData:
    """Load sequences into a SequenceData container based on config."""
    _genomic_region_fasta = "genomic_region" in cfg and cfg.genomic_region.get("fasta_file") is not None

    if _genomic_region_fasta:
        logger.info("Skipping sequence encoding: genomic_region will fetch sequences from FASTA")
        return SequenceData.from_integer_encoded_with_model(
            torch.empty(0, model.input_length, dtype=torch.long),
            model=model,
        )

    if cfg.data.get("source") == "synthetic":
        sequences, meta = load_sequences_from_synthetic(cfg.data, model.input_length)
        seq_data = SequenceData.from_integer_encoded_with_model(sequences, model=model, metadata_df=meta)
        logger.info(f"Generated {len(seq_data)} synthetic sequences, shape {seq_data.integer_encoded.shape}")
        return seq_data

    if cfg.data.get("source") == "fasta":
        seq_strings, meta = load_sequences_from_fasta(cfg.data)
        seq_data = SequenceData.from_model(seq_strings, model=model, metadata_df=meta)
        logger.info(f"Loaded {len(seq_data)} sequences from FASTA, shape {seq_data.integer_encoded.shape}")
        return seq_data

    if cfg.data.get("zarr_root") is not None:
        sequences, meta = load_sequences_from_zarr(cfg.data)
        seq_data = SequenceData.from_integer_encoded_with_model(sequences, model=model, metadata_df=meta)
        logger.info(f"Loaded {len(seq_data)} sequences from zarr, shape {seq_data.integer_encoded.shape}")
        return seq_data

    # Default: tabular file
    meta = load_sequences_from_tabular(cfg.data)
    seq_data = SequenceData.from_model(
        meta[cfg.data.sequence_column].tolist(),
        model=model,
        metadata_df=meta,
    )
    logger.info(f"Encoded {len(seq_data)} sequences, shape {seq_data.integer_encoded.shape}")
    return seq_data
