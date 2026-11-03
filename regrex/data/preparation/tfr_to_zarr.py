"""Convert published TFRecord datasets (Enformer/Basenji2, Borzoi) into RegRex zarr stores.

The canonical RegRex zarr layout is produced by
:func:`regrex.data.preparation.zarr_build.write_species` (which bins bigWigs). This module writes the
*same* on-disk contract -- ``seq`` / ``target`` / ``id`` arrays, group + array attrs, and the
``sequences``/``tracks`` annotations (see :mod:`regrex.data.storage.annotations`) -- but sources
sequences and targets from the published TFRecords instead of re-binning bigWigs. This
reproduces the official
train/valid/test (Enformer) or cross-validation fold (Borzoi) partitions exactly, so a model
trained here matches what ``enformer-pytorch`` / ``borzoi-pytorch`` were trained on.

Two source layouts are supported (see :data:`SOURCE_SPECS`):

* ``enformer`` (``gs://basenji_barnyard``): ``sequence`` stored one-hot ``uint8`` at
  131072 bp; ``target`` ``float16`` ``(896, tracks)``. The Enformer model input (196608 bp)
  is *longer* than the stored sequence, so the stored ``seq`` is re-extracted from the genome
  FASTA using the window coordinates in ``sequences.bed``; the central 131072 bp of the
  extraction is verified base-for-base against the TFRecord one-hot.
* ``borzoi`` (``gs://borzoi-paper``): ``sequence`` stored as integer codes ``uint8`` at the
  full 524288 bp; ``target`` ``float16`` ``(6144, tracks)``. No FASTA is required (the full
  model input is already in the record); FASTA verification is optional.

TFRecords carry no coordinates: alignment relies on the Basenji contract that record *j* of
shard *i* of split *S* is row ``i * records_per_shard + j`` of split *S* in ``sequences.bed``
(splits/folds are contiguous, shards numbered). The FASTA sequence check validates this
alignment end-to-end -- a misalignment would surface as a sequence mismatch.
"""

from __future__ import annotations

import functools
import multiprocessing as mp
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import zarr
from pyfaidx import Fasta
from zarr.codecs import Blosc

from regrex.data.storage.annotation_access import publish_frame, set_annotation_variables
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import ROLE_SPLIT, AnnotationVariable, VariableInfo, split_info
from regrex.data.storage.dataset_store import stamp_schema_version
from regrex.data.storage.validation import invalidate_validation
from regrex.utils.crop_geometry import (
    center_crop_bins_to_bp,
    center_pad_offsets,
    centered_window_start,
    clip_window_to_chromosome,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import rglob as _glob
from regrex.utils.remote_paths import rjoin as _join
from regrex.utils.sequence_encoding import N_INDEX, NUM_BASES, seq_to_indices

logger = setup_logger(__name__)

# TFRecord shards are ZLIB-compressed tf.train.Example protos with two bytes features.
TFRECORD_COMPRESSION = "ZLIB"
SEQ_FEATURE = "sequence"
TARGET_FEATURE = "target"
MAX_ID_LEN = 100

SEQUENCE_VARIABLES: dict[str, str | VariableInfo] = {
    "left_pad": "Synthetic padding bases on the left of the central model-input window (bp).",
    "right_pad": "Synthetic padding bases on the right of the central model-input window (bp).",
    "wide_left_pad": "Synthetic padding bases on the left of the full stored window, including the shift_pad flank (bp).",
    "wide_right_pad": "Synthetic padding bases on the right of the full stored window, including the shift_pad flank (bp).",
    "tgt_n_left_invalid": "Number of target bins invalid on the left edge due to target-window padding.",
    "tgt_n_right_invalid": "Number of target bins invalid on the right edge due to target-window padding.",
    "fold": (
        "Raw source split/fold label from sequences.bed (e.g. train/valid/test for Enformer, "
        "or foldN for Borzoi's cross-validation folds); not itself a train/val/test split."
    ),
    "split": split_info("Normalized train/val/test split, derived from the source's split/fold label."),
}
"""Descriptions of the sequences columns :func:`convert_species` writes."""

TRACK_VARIABLES: dict[str, str | VariableInfo] = {
    "description": "Track description from the source dataset's targets.txt.",
}
"""Descriptions of the tracks columns :func:`convert_species` writes beyond ``track_id``."""


@dataclass(frozen=True)
class SourceSpec:
    """How a published TFRecord dataset stores its ``sequence`` feature.

    Attributes:
        name: Source identifier.
        seq_encoding: ``"onehot"`` -> ``uint8`` one-hot ``(L, 4)`` (Enformer/Basenji2);
            ``"index"`` -> ``uint8`` integer codes ``(L,)`` (Borzoi).
        default_split_map: Maps raw ``sequences.bed`` split labels to the normalized
            ``{train, val, test}`` values the RegRex orthology reader expects. ``None`` for
            fold-based sources whose mapping is supplied per run.
    """

    name: str
    seq_encoding: Literal["onehot", "index"]
    default_split_map: dict[str, str] | None = None


SOURCE_SPECS: dict[str, SourceSpec] = {
    "enformer": SourceSpec(
        name="enformer",
        seq_encoding="onehot",
        default_split_map={"train": "train", "valid": "val", "test": "test"},
    ),
    "borzoi": SourceSpec(name="borzoi", seq_encoding="index", default_split_map=None),
}


def decode_sequence(raw: bytes, encoding: Literal["onehot", "index"], seq_length: int) -> np.ndarray:
    """Decode a TFRecord ``sequence`` feature to integer indices.

    Args:
        raw: Raw feature bytes.
        encoding: ``"onehot"`` (``uint8`` ``(L, 4)``) or ``"index"`` (``uint8`` ``(L,)``).
        seq_length: Expected sequence length ``L`` (bp).

    Returns:
        1-D ``int8`` array of length ``seq_length``, RegRex encoding A=0,C=1,G=2,T=3,N=4.
        For one-hot input, an all-zero row (Basenji's encoding for ``N``) maps to ``N_INDEX``
        (``argmax`` alone would wrongly map it to A=0).
    """
    buf = np.frombuffer(raw, dtype=np.uint8)
    if encoding == "onehot":
        expected = seq_length * NUM_BASES
        if buf.size != expected:
            msg = f"one-hot sequence has {buf.size} bytes, expected {expected} ({seq_length}x{NUM_BASES})"
            logger.error(msg)
            raise ValueError(msg)
        onehot = buf.reshape(seq_length, NUM_BASES)
        idx = onehot.argmax(axis=1).astype(np.int8)
        idx[onehot.sum(axis=1) == 0] = N_INDEX  # all-zero one-hot == N
        return idx
    if encoding == "index":
        if buf.size != seq_length:
            msg = f"index sequence has {buf.size} bytes, expected {seq_length}"
            logger.error(msg)
            raise ValueError(msg)
        idx = buf.astype(np.int8)
        max_code = int(idx.max()) if idx.size else 0
        if max_code > N_INDEX:
            msg = f"index sequence has code {max_code} > N_INDEX={N_INDEX}; unexpected base encoding"
            logger.error(msg)
            raise ValueError(msg)
        return idx
    msg = f"unknown sequence encoding {encoding!r}"
    logger.error(msg)
    raise ValueError(msg)


def decode_target(raw: bytes, target_bins: int, num_targets: int) -> np.ndarray:
    """Decode a TFRecord ``target`` feature to a ``(target_bins, num_targets)`` float16 array."""
    tgt = np.frombuffer(raw, dtype=np.float16)
    expected = target_bins * num_targets
    if tgt.size != expected:
        msg = f"target has {tgt.size} values, expected {expected} ({target_bins}x{num_targets})"
        logger.error(msg)
        raise ValueError(msg)
    return tgt.reshape(target_bins, num_targets)


def _shard_index(path: str) -> int:
    """Numeric shard index from a ``{split}-{genome}-{idx}.tfr`` filename."""
    m = re.search(r"-(\d+)\.tfr$", path)
    if m is None:
        msg = f"cannot parse shard index from {path}"
        logger.error(msg)
        raise ValueError(msg)
    return int(m.group(1))


def _list_shards(tfr_dir: str | Path, split_label: str, genome_index: int | None) -> list[str]:
    """Sorted (by numeric index) TFRecord shard paths for one split/fold and genome.

    Basenji/Enformer names shards ``{split}-{genome}-{idx}.tfr`` (species share a dir);
    Borzoi names them ``{fold}-{idx}.tfr`` (species in separate dirs, ``genome_index=None``).
    """
    prefix = f"{split_label}-{genome_index}-" if genome_index is not None else f"{split_label}-"
    pattern = _join(tfr_dir, f"{prefix}*.tfr")
    shards = sorted(_glob(pattern), key=_shard_index)
    if not shards:
        msg = f"no shards matching {pattern}"
        logger.error(msg)
        raise ValueError(msg)
    return shards


def _iter_examples(shards: list[str]):
    """Yield raw (sequence_bytes, target_bytes) tuples across shards in order."""
    import tensorflow as tf  # heavy import; only needed to read .tfr files

    for shard in shards:
        for raw in tf.data.TFRecordDataset([shard], compression_type=TFRECORD_COMPRESSION):
            ex = tf.train.Example()
            ex.ParseFromString(raw.numpy())
            feats = ex.features.feature
            yield (
                feats[SEQ_FEATURE].bytes_list.value[0],
                feats[TARGET_FEATURE].bytes_list.value[0],
            )


def _chrom_length(fa: Fasta, chrom: str) -> tuple[str, int]:
    """Resolve a chromosome name (with chr/nochr fallback) and return ``(name, length)``."""
    if chrom in fa:
        return chrom, len(fa[chrom])
    alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
    if alt in fa:
        return alt, len(fa[alt])
    msg = f"chromosome {chrom!r} (and alt {alt!r}) not in FASTA"
    logger.error(msg)
    raise KeyError(msg)


def extract_padded_indices(fa: Fasta, chrom: str, start: int, end: int, length: int) -> tuple[np.ndarray, int, int]:
    """Extract ``length`` bp centered on ``[start, end)`` and return integer indices.

    Mirrors :func:`regrex.data.preparation.zarr_build.write_species` chromosome-end handling: the window
    is centred with the shared convention
    (:func:`~regrex.utils.crop_geometry.centered_window_start`) and fetched with
    :func:`fetch_padded_window`, so positions beyond a contig end are filled with ``N``
    (when the whole contig is spanned) or ``'.'`` padding otherwise.

    Args:
        fa: Open ``pyfaidx.Fasta`` handle.
        chrom: Chromosome name (chr/nochr fallback applied).
        start: 0-based window start.
        end: 0-based exclusive window end.
        length: Target stored length (bp).

    Returns:
        ``(indices, left_pad, right_pad)`` where ``indices`` is ``int8`` of shape
        ``(length,)`` (A=0,C=1,G=2,T=3,N=4, '.'=-1) and the pads count contig-end fill bases.
    """
    name, chrom_len = _chrom_length(fa, chrom)
    window_start = centered_window_start(start, end - start, length)
    return fetch_padded_window(fa, name, window_start, window_start + length)


def fetch_padded_window(fa: Fasta, chrom: str, window_start: int, window_end: int) -> tuple[np.ndarray, int, int]:
    """Fetch the explicit genomic window ``[window_start, window_end)`` as integer indices, padded at contig ends.

    The window is never shifted (:func:`~regrex.utils.crop_geometry.clip_window_to_chromosome`):
    positions beyond a contig end are filled with ``N`` when the whole contig is spanned, or ``'.'``
    padding otherwise, and counted in the returned ``(left_pad, right_pad)``.

    Args:
        fa: Open ``pyfaidx.Fasta`` handle.
        chrom: Resolved chromosome name (present in ``fa``).
        window_start: 0-based window start; may be negative.
        window_end: 0-based exclusive window end; may exceed the contig length.

    Returns:
        ``(indices, left_pad, right_pad)`` with ``indices`` of shape ``(window_end - window_start,)``.
    """
    chrom_len = len(fa[chrom])
    new_start, new_end, left_pad, right_pad = clip_window_to_chromosome(window_start, window_end, chrom_len)
    seq = str(fa[chrom][new_start:new_end].seq)
    use_n_padding = new_start == 0 and new_end == chrom_len and (left_pad > 0 or right_pad > 0)
    pad_char = "N" if use_n_padding else "."
    if left_pad or right_pad:
        seq = pad_char * left_pad + seq + pad_char * right_pad
    length = window_end - window_start
    if len(seq) != length:
        msg = f"extracted {len(seq)} bp for {chrom}:{new_start}-{new_end}, expected {length}"
        logger.error(msg)
        raise ValueError(msg)
    return seq_to_indices(seq), left_pad, right_pad


def _stored_seq_and_pads(
    fa: Fasta | None,
    spec: SourceSpec,
    seq_raw: bytes,
    chrom: str,
    start: int,
    end: int,
    input_length: int,
    tfr_seq_length: int,
    shift_pad: int,
) -> tuple[np.ndarray, int, int, int, int]:
    """Build the stored sequence for one record, plus its central and stored-window pad counts.

    The stored sequence spans ``input_length + 2 * shift_pad`` bp (the model input plus the flank
    the dataset-side stochastic shift crops within). It is derived from the central
    ``input_length`` window by extending ``shift_pad`` bases on each side (not re-centred), as in
    :func:`regrex.data.preparation.zarr_build.write_species`, so the central ``input_length`` slice of the stored
    array is exactly the unshifted model input. ``(left_pad, right_pad)`` describe that central
    window (the geometry coords and target validity are defined on);
    ``(wide_left_pad, wide_right_pad)`` describe the full stored row, so a crop at any shift can
    mark contig-end fill in the flanks.

    The record's own sequence can only be used when it already spans the full stored width, i.e.
    an ``index``-encoded source at ``input_length == tfr_seq_length`` with ``shift_pad == 0``;
    otherwise the sequence is re-extracted from the genome FASTA.

    Returns:
        ``(stored_idx, left_pad, right_pad, wide_left_pad, wide_right_pad)``.
    """
    l_wide = input_length + 2 * shift_pad
    needs_extraction = spec.seq_encoding == "onehot" or input_length != tfr_seq_length or shift_pad > 0
    if fa is None:
        if needs_extraction:
            msg = f"FASTA required to build a {l_wide} bp stored sequence (input {input_length}, shift_pad {shift_pad})"
            logger.error(msg)
            raise ValueError(msg)
        # No FASTA: cannot tell whether the window crosses a contig boundary. Conservative choice
        # (treat every base as real); pass fasta_path to get correct pads for boundary windows.
        return decode_sequence(seq_raw, spec.seq_encoding, tfr_seq_length), 0, 0, 0, 0

    name, chrom_len = _chrom_length(fa, chrom)
    full_start = centered_window_start(start, end - start, input_length)
    _, _, left_pad, right_pad = clip_window_to_chromosome(full_start, full_start + input_length, chrom_len)
    if needs_extraction:
        stored_idx, wide_left_pad, wide_right_pad = fetch_padded_window(
            fa, name, full_start - shift_pad, full_start + input_length + shift_pad
        )
    else:
        stored_idx = decode_sequence(seq_raw, spec.seq_encoding, tfr_seq_length)
        wide_left_pad, wide_right_pad = left_pad, right_pad
    return stored_idx, left_pad, right_pad, wide_left_pad, wide_right_pad


def _target_invalid_counts(
    left_pad: int,
    right_pad: int,
    input_length: int,
    target_bins: int,
    bin_size: int,
) -> tuple[int, int]:
    """Return leading/trailing invalid target bins for a centred target window.

    The target window is the central ``target_bins`` of the ``input_length // bin_size`` input
    bins (:func:`~regrex.utils.crop_geometry.center_crop_bins_to_bp`), the bins a model that
    crops its binned output predicts.
    """
    if target_bins * bin_size > input_length:
        msg = f"Centered target length {target_bins * bin_size} is incompatible with input_length={input_length}"
        logger.error(msg)
        raise ValueError(msg)

    target_start, target_end = center_crop_bins_to_bp(input_length, bin_size, target_bins)
    # Odd bin-count differences leave a larger crop margin on the right.
    target_left_pad = max(0, left_pad - target_start)
    target_right_pad = max(0, right_pad - (input_length - target_end))
    n_left_invalid = min(target_bins, (target_left_pad + bin_size - 1) // bin_size)
    n_right_invalid = min(target_bins, (target_right_pad + bin_size - 1) // bin_size)
    return n_left_invalid, n_right_invalid


# Per-track columns from targets.txt needed to reproduce Borzoi's soft-clip ("squashed scale")
# target transform and its inverse. The transform is baked into the stored TFRecord targets, so
# values must be inverted per-track from these (never hard-coded: clip_soft/scale/sum_stat vary
# by assay). See baskerville hound_data_read.py / borzoi-pytorch undo_squashed_scale.
TRACK_PARAM_COLUMNS = ("clip", "clip_soft", "scale", "sum_stat", "strand_pair")


def _read_targets_txt(species_dir: str | Path, num_targets: int) -> tuple[list[str], list[str], pd.DataFrame]:
    """Read ``targets.txt``; return ``(identifiers, descriptions, targets_df)``, asserting the count."""
    targets = pd.read_csv(_join(species_dir, "targets.txt"), sep="\t")
    if len(targets) != num_targets:
        msg = f"targets.txt has {len(targets)} rows, statistics.json says num_targets={num_targets}"
        logger.error(msg)
        raise ValueError(msg)
    identifiers = targets["identifier"].astype(str).tolist()
    descriptions = targets["description"].astype(str).tolist() if "description" in targets else identifiers
    return identifiers, descriptions, targets


def _ordered_split_labels(labels: pd.Series) -> list[str]:
    """Unique split labels in order of first appearance."""
    seen: list[str] = []
    for lab in labels:
        if lab not in seen:
            seen.append(lab)
    return seen


def _fold_to_int(label: str) -> int:
    """Parse a ``foldN`` cross-validation label into its integer index."""
    m = re.fullmatch(r"fold(\d+)", str(label))
    if m is None:
        msg = f"expected a 'foldN' label, got {label!r}"
        logger.error(msg)
        raise ValueError(msg)
    return int(m.group(1))


def _build_fold_split_map(labels: Sequence[str], val_folds: Sequence[int], test_folds: Sequence[int]) -> dict[str, str]:
    """Map ``foldN`` labels to ``{train, val, test}`` for one cross-validation replicate."""
    val_set, test_set = set(val_folds), set(test_folds)
    overlap = val_set & test_set
    if overlap:
        msg = f"folds {sorted(overlap)} listed in both val_folds and test_folds"
        logger.error(msg)
        raise ValueError(msg)
    return {
        lab: ("test" if _fold_to_int(lab) in test_set else "val" if _fold_to_int(lab) in val_set else "train")
        for lab in labels
    }


def _with_fold_splits(
    coords: pd.DataFrame, val_folds: Sequence[int], test_folds: Sequence[int], source: str
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return ``coords`` with ``split`` regenerated from its ``fold`` column, plus split counts."""
    if "fold" not in coords.columns:
        msg = f"{source} has no 'fold' column; cannot reassign splits"
        logger.error(msg)
        raise ValueError(msg)
    mapping = _build_fold_split_map(_ordered_split_labels(coords["fold"]), val_folds, test_folds)
    coords = coords.assign(split=coords["fold"].map(mapping))
    counts = coords["split"].value_counts().to_dict()
    logger.info(f"assigned splits val={list(val_folds)} test={list(test_folds)}: {counts}")
    return coords, counts


def assign_dataset_splits_from_folds(
    store_path: str | Path, species: str, val_folds: Sequence[int], test_folds: Sequence[int]
) -> dict[str, int]:
    """Regenerate a dataset's ``split`` variable from its ``fold`` variable, keeping it consistent.

    Reads the species' registered ``sequences`` annotation, recomputes ``split`` from its ``fold``
    variable, and replaces the ``split`` variable in place via
    :func:`regrex.data.storage.annotation_access.set_annotation_variables`. Only the ``split`` variable is touched, never
    the sequence/target arrays or any other annotation variable.

    Args:
        store_path: The ``*.zarr`` store of the dataset.
        species: Species group whose ``sequences`` annotation to update.
        val_folds: Fold indices assigned to ``val``.
        test_folds: Fold indices assigned to ``test``.

    Returns:
        Per-split window counts.
    """
    frame = resolve(store_path, species, "sequences").read(["id", "fold"])
    updated, counts = _with_fold_splits(frame, val_folds, test_folds, f"[{species}] sequence annotation")
    set_annotation_variables(
        store_path,
        species,
        "sequences",
        {
            "split": AnnotationVariable(
                updated["split"].to_numpy(),
                description="Split reassigned from the fold column for a chosen val/test fold replicate.",
                role=ROLE_SPLIT,
                attrs={"method": "fold_reassignment", "val_folds": list(val_folds), "test_folds": list(test_folds)},
            )
        },
        produced_by="regrex.data.preparation.tfr_to_zarr.assign_dataset_splits_from_folds",
        overwrite=True,
    )
    return counts


def convert_species(
    species_dir: str | Path,
    species_name: str,
    genome_index: int | None,
    out_zarr: str | Path,
    *,
    source: str,
    input_length: int,
    bin_size: int,
    fasta_path: str | Path | None = None,
    target_dtype: str = "float16",
    split_map: dict[str, str] | None = None,
    val_folds: Sequence[int] | None = None,
    test_folds: Sequence[int] | None = None,
    shift_pad: int = 0,
    chunk_size: int = 4,
    chunk_tracks: int | None = None,
    verify_every: int = 500,
    n_workers: int = 1,
    limit: int | None = None,
) -> dict:
    """Convert one species of a TFRecord dataset into a RegRex zarr group.

    Args:
        species_dir: Directory with ``statistics.json``, ``targets.txt``, ``sequences.bed``,
            and ``tfrecords/``. May be a local path or an fsspec URL (e.g.
            ``gs://s2f-data/borzoi-paper/data/hg38``).
        species_name: Name of the zarr group to create (e.g. ``"human"``).
        genome_index: Genome index in Basenji shard names (``{split}-{genome_index}-*``);
            ``None`` for Borzoi's ``{fold}-*`` names (species already in separate dirs).
        out_zarr: Path to the zarr store (a group is created/overwritten under it). Local path
            or fsspec URL (``gs://s2f-data/.../dataset.zarr``); GCS writes need ``gcsfs``.
        source: Key into :data:`SOURCE_SPECS` (``"enformer"`` or ``"borzoi"``).
        input_length: Stored sequence length (bp). For ``enformer`` (> stored 131072) the
            sequence is re-extracted from ``fasta_path``; must equal the stored length for
            ``borzoi``.
        bin_size: Base pairs per target bin (must match ``statistics.json`` ``pool_width``).
        fasta_path: Genome FASTA, required when re-extraction/verification is needed.
        target_dtype: On-disk dtype for the ``target`` array (``"float16"`` or ``"float32"``).
        split_map: Explicit raw-bed-label -> ``{train, val, test}`` mapping. For Enformer this
            defaults to the source's ``default_split_map``. Takes precedence over
            ``val_folds``/``test_folds``.
        val_folds: For fold-based sources (Borzoi), fold indices assigned to ``val``; the rest
            (minus ``test_folds``) become ``train``. Borzoi folds are a cross-validation
            partition, *not* a fixed split -- each published replicate holds out different
            folds. The ``fold`` column is stored as ground truth so the ``split`` column can be
            regenerated for any replicate via :func:`assign_dataset_splits_from_folds` without
            re-converting the arrays.
        test_folds: For fold-based sources, fold indices assigned to ``test``.
        shift_pad: Flank (bp) stored on each side of ``input_length`` so the dataset-side
            stochastic-shift augmentation crops within real genomic sequence instead of padding.
            The stored ``seq`` is ``input_length + 2*shift_pad`` wide and its central
            ``input_length`` window is the unshifted model input; coords and target validity stay
            defined on that central window. ``>0`` requires ``fasta_path`` for every source (the
            records carry no flank beyond their own window) and caps the usable ``max_shift``.
        chunk_size: Windows per zarr chunk. Use 1 for Borzoi (a single record's target is
            ~90 MB, so multi-record chunks are unwieldy and hurt random-access training).
        chunk_tracks: Tracks per target chunk; defaults to ``min(512, num_targets)``. Pass
            ``num_targets`` for Borzoi so each record's target is one chunk object (no track
            splitting), which is optimal when training reads all tracks.
        verify_every: FASTA-verify every Nth record (0 disables). Verification decodes the
            TFRecord sequence and checks it matches the stored/extracted sequence.
        n_workers: Parallel workers. ``>1`` dispatches one worker per shard across a process
            pool (writing to distinct global indices; requires ``chunk_size=1`` so no two
            workers touch the same chunk) -- essential for Borzoi, whose 93 MB targets are
            CPU-bound to (de)compress. Relies on a constant records-per-shard (Basenji/Borzoi
            guarantee this; short shards are caught per-shard).
        limit: If set, only convert the first ``limit`` records (both paths; for testing).

    Returns:
        Summary dict with counts and per-split totals.
    """
    species_dir = str(species_dir)
    spec = SOURCE_SPECS[source]
    stats = pd.read_json(_join(species_dir, "statistics.json"), typ="series").to_dict()
    tfr_seq_length = int(stats["seq_length"])
    num_targets = int(stats["num_targets"])
    target_bins = int(stats["target_length"])
    pool_width = int(stats["pool_width"])
    if pool_width != bin_size:
        msg = f"bin_size={bin_size} != statistics pool_width={pool_width}"
        logger.error(msg)
        raise ValueError(msg)
    if input_length < tfr_seq_length:
        msg = f"input_length={input_length} < stored TFRecord seq_length={tfr_seq_length}"
        logger.error(msg)
        raise ValueError(msg)

    # FASTA is *structurally* required only when the stored sequence is re-extracted from the
    # genome (one-hot sources, or a wider input_length than the record stores). Verification also
    # needs a FASTA, but it is optional: if requested without one (e.g. Borzoi's default
    # verify_every with no fasta_path), skip verification with a warning rather than failing.
    if shift_pad < 0:
        msg = f"shift_pad={shift_pad} must be >= 0"
        logger.error(msg)
        raise ValueError(msg)
    # shift_pad>0 also forces re-extraction: the records hold no flank beyond their own window.
    structurally_needs_fasta = spec.seq_encoding == "onehot" or input_length != tfr_seq_length or shift_pad > 0
    if structurally_needs_fasta and fasta_path is None:
        msg = (
            f"source {source!r} with input_length={input_length}, shift_pad={shift_pad} requires "
            "fasta_path (sequence is re-extracted)"
        )
        logger.error(msg)
        raise ValueError(msg)
    if verify_every and fasta_path is None:
        logger.warning(f"verify_every={verify_every} but no fasta_path given; skipping sequence verification")
        verify_every = 0
    fa = Fasta(str(fasta_path)) if fasta_path is not None else None

    identifiers, descriptions, targets_df = _read_targets_txt(species_dir, num_targets)

    bed = pd.read_csv(
        _join(species_dir, "sequences.bed"), sep="\t", header=None, names=["chrom", "start", "end", "split_label"]
    )

    bed_labels = _ordered_split_labels(bed["split_label"])
    if split_map is None:
        split_map = spec.default_split_map
    if split_map is None:  # fold-based source: derive split from val/test fold indices
        if val_folds is None or test_folds is None:
            msg = (
                f"source {source!r} is fold-based: pass val_folds and test_folds (a CV replicate "
                f"choice) or an explicit split_map. Folds present: {bed_labels}"
            )
            logger.error(msg)
            raise ValueError(msg)
        split_map = _build_fold_split_map(bed_labels, val_folds, test_folds)
    n_total = len(bed) if limit is None else min(limit, len(bed))
    unknown = set(bed["split_label"]) - set(split_map)
    if unknown:
        msg = f"sequences.bed has split labels {sorted(unknown)} absent from split_map {sorted(split_map)}"
        logger.error(msg)
        raise ValueError(msg)

    tfr_dir = _join(species_dir, "tfrecords")
    comp = Blosc(cname="zstd", clevel=5, shuffle=2)
    root = zarr.open_group(str(out_zarr), mode="a")
    stamp_schema_version(root)
    invalidate_validation(root)
    g = root.require_group(species_name)
    for arr in ("seq", "target", "id"):
        if arr in g:
            del g[arr]

    # Stored width includes the shift flank; the reader recovers input_length as
    # seq.shape[1] - 2*shift_pad and crops the central window (offset 0 == unshifted model input).
    l_wide = input_length + 2 * shift_pad
    seq_arr = g.create_array("seq", shape=(n_total, l_wide), chunks=(chunk_size, l_wide), dtype="int8", compressor=comp)
    seq_arr.attrs["shift_pad"] = shift_pad
    track_chunk = min(512, num_targets) if chunk_tracks is None else min(chunk_tracks, num_targets)
    tgt_arr = g.create_array(
        "target",
        shape=(n_total, target_bins, num_targets),
        chunks=(chunk_size, target_bins, track_chunk),
        dtype=target_dtype,
        compressor=comp,
    )
    tgt_arr.attrs["target_mode"] = "central_window"
    tgt_arr.attrs["target_length"] = target_bins * bin_size
    tgt_arr.attrs["bin_size"] = bin_size
    tgt_arr.attrs["source"] = source
    # Per-track transform params (for the Borzoi soft-clip inverse); stored so the transform is
    # reproducible from the zarr alone. Values are already applied to the stored targets.
    for col in TRACK_PARAM_COLUMNS:
        if col in targets_df:
            tgt_arr.attrs[f"track_{col}"] = targets_df[col].tolist()

    # Global index where each fold's records start (fold appearance order == zarr write order).
    offsets, _off = {}, 0
    for _lab in bed_labels:
        offsets[_lab] = _off
        _off += int((bed["split_label"] == _lab).sum())

    coords_rows: list[dict] = []
    mismatches = 0

    if n_workers > 1:
        if chunk_size != 1:
            msg = f"n_workers>1 requires chunk_size=1 (got {chunk_size}); concurrent workers must not share a chunk"
            logger.error(msg)
            raise ValueError(msg)
        rps = _records_per_shard(tfr_dir, bed_labels[0], genome_index)
        logger.info(f"[{species_name}] parallel: {rps} records/shard, {n_workers} workers")
        coords_rows, mismatches = _convert_parallel(
            out_zarr,
            species_name,
            source,
            tfr_dir,
            genome_index,
            bed,
            bed_labels,
            offsets,
            split_map,
            rps,
            input_length,
            tfr_seq_length,
            target_bins,
            bin_size,
            num_targets,
            target_dtype,
            fasta_path,
            n_workers,
            verify_every,
            shift_pad,
            limit,
        )
        running = len(coords_rows)
    else:
        seq_buf: list[np.ndarray] = []
        tgt_buf: list[np.ndarray] = []
        running = 0
        done = False

        def _flush() -> None:
            # Write buffered records as a chunk-aligned block. Row-at-a-time writes into a
            # (chunk_size, ...) array force a read-modify-write of each chunk object -- ruinous
            # on GCS. Buffering to chunk_size keeps writes to one object each.
            if not seq_buf:
                return
            seq_arr[running - len(seq_buf) : running] = np.stack(seq_buf)
            tgt_arr[running - len(tgt_buf) : running] = np.stack(tgt_buf)
            seq_buf.clear()
            tgt_buf.clear()

        for label in bed_labels:
            bed_sub = bed[bed["split_label"] == label]
            shards = _list_shards(tfr_dir, label, genome_index)
            examples = _iter_examples(shards)
            for row, (seq_raw, tgt_raw) in zip(bed_sub.itertuples(index=False), examples, strict=False):
                chrom, start, end = str(row.chrom), int(row.start), int(row.end)
                target = decode_target(tgt_raw, target_bins, num_targets)

                stored_idx, left_pad, right_pad, wide_left_pad, wide_right_pad = _stored_seq_and_pads(
                    fa, spec, seq_raw, chrom, start, end, input_length, tfr_seq_length, shift_pad
                )

                n_left_invalid, n_right_invalid = _target_invalid_counts(
                    left_pad, right_pad, input_length, target_bins, bin_size
                )
                if verify_every and (running % verify_every == 0):
                    if not _verify_record(fa, spec, seq_raw, tfr_seq_length, chrom, start, end, input_length):
                        mismatches += 1

                seq_buf.append(stored_idx)
                tgt_buf.append(target.astype(target_dtype))
                coords_rows.append(
                    {
                        "chromosome": chrom,
                        "start": start,
                        "end": end,
                        "id": f"{chrom}_{start}_{end}",
                        "left_pad": left_pad,
                        "right_pad": right_pad,
                        "wide_left_pad": wide_left_pad,
                        "wide_right_pad": wide_right_pad,
                        "tgt_n_left_invalid": n_left_invalid,
                        "tgt_n_right_invalid": n_right_invalid,
                        "fold": label,
                        "split": split_map[label],
                    }
                )
                running += 1
                if len(seq_buf) == chunk_size:
                    _flush()
                if running % 2000 == 0:
                    logger.info(f"[{species_name}] {running}/{n_total} records written")
                if limit is not None and running >= limit:
                    done = True
                    break
            # Exhaustion check (both directions): the shards for a split must hold exactly as many
            # records as its sequences.bed rows. zip(strict=False) stops at bed exhaustion, so
            # without this an extra/duplicate record (or a short bed) is silently dropped and the
            # running==n_total guard still passes. Skipped under `limit` (deliberate truncation).
            if limit is None and next(examples, None) is not None:
                msg = (
                    f"[{species_name}] split '{label}' has more TFRecord examples than "
                    f"sequences.bed rows ({len(bed_sub)}) -- extra/duplicate records or wrong bed"
                )
                logger.error(msg)
                raise ValueError(msg)
            if done:
                break
        _flush()  # remaining tail (< chunk_size)

    if fa is not None:
        fa.close()
    if verify_every and mismatches:
        msg = f"[{species_name}] {mismatches} FASTA/TFRecord sequence mismatches -- alignment or genome build is wrong"
        logger.error(msg)
        raise ValueError(msg)
    if limit is None and running != n_total:
        # sequences.bed row count must equal the TFRecord record count; a shortfall means a
        # missing/corrupt shard, which would silently truncate and misalign the arrays.
        msg = f"[{species_name}] wrote {running} records but sequences.bed has {n_total} (missing/extra TFRecords?)"
        logger.error(msg)
        raise ValueError(msg)

    # Explicit columns (drops the parallel path's internal "gidx" sort key).
    coords = pd.DataFrame(coords_rows)[
        [
            "chromosome",
            "start",
            "end",
            "id",
            "left_pad",
            "right_pad",
            "wide_left_pad",
            "wide_right_pad",
            "tgt_n_left_invalid",
            "tgt_n_right_invalid",
            "fold",
            "split",
        ]
    ]
    id_list = coords["id"].tolist()
    max_id = max(MAX_ID_LEN, max(len(s) for s in id_list))
    id_arr = g.create_array("id", shape=(running,), chunks=(chunk_size,), dtype=f"U{max_id}", compressor=comp)
    id_arr[:] = np.array(id_list, dtype=f"U{max_id}")
    id_arr.attrs["description"] = "Window identifiers aligned row-for-row with the sequence annotation"

    provenance = {
        "source": source,
        "species_dir": str(species_dir),
        "genome_index": genome_index,
        "input_length": input_length,
        "bin_size": bin_size,
        "shift_pad": shift_pad,
        "fasta": str(fasta_path) if fasta_path is not None else None,
    }
    sequences_entry = publish_frame(
        out_zarr,
        species_name,
        "sequences",
        coords,
        description=f"Sequences converted from {source} TFRecords in {species_dir} ({input_length} bp).",
        variables=SEQUENCE_VARIABLES,
        produced_by="regrex.data.preparation.tfr_to_zarr.convert_species",
        provenance=provenance,
    )
    tracks_frame = pd.DataFrame({"track_id": identifiers, "description": descriptions})
    tracks_entry = publish_frame(
        out_zarr,
        species_name,
        "tracks",
        tracks_frame,
        description=f"Tracks converted from {source} TFRecords in {species_dir} ({num_targets} tracks).",
        variables=TRACK_VARIABLES,
        produced_by="regrex.data.preparation.tfr_to_zarr.convert_species",
        provenance=provenance,
    )

    summary = {
        "species": species_name,
        "n_records": running,
        "input_length": input_length,
        "target_shape": (running, target_bins, num_targets),
        "target_dtype": target_dtype,
        "per_split": coords["split"].value_counts().to_dict(),
        "sequences_path": sequences_entry.path,
        "tracks_path": tracks_entry.path,
        "verified_mismatches": mismatches,
    }
    logger.info(f"[{species_name}] done: {summary}")
    return summary


def _verify_record(
    fa: Fasta,
    spec: SourceSpec,
    seq_raw: bytes,
    tfr_seq_length: int,
    chrom: str,
    start: int,
    end: int,
    input_length: int,
) -> bool:
    """Check the FASTA extraction agrees with the TFRecord-stored sequence over their overlap.

    Extracts ``input_length`` bp centered on the window, then compares the central
    ``tfr_seq_length`` bp against the decoded TFRecord sequence. Returns ``True`` on match.
    """
    tfr_idx = decode_sequence(seq_raw, spec.seq_encoding, tfr_seq_length)
    fasta_idx, _, _ = extract_padded_indices(fa, chrom, start, end, input_length)
    off, _ = center_pad_offsets(tfr_seq_length, input_length)
    central = fasta_idx[off : off + tfr_seq_length]
    # One-hot N (all-zero) decodes to N_INDEX; FASTA N also encodes to N_INDEX, so compare directly.
    if not np.array_equal(central, tfr_idx):
        n_diff = int((central != tfr_idx).sum())
        logger.warning(f"seq mismatch at {chrom}:{start}-{end}: {n_diff}/{tfr_seq_length} bp differ")
        return False
    return True


def _records_per_shard(tfr_dir: str, first_label: str, genome_index: int | None) -> int:
    """Count records in the first shard (Basenji/Borzoi write a constant count per shard)."""
    first_shard = _list_shards(tfr_dir, first_label, genome_index)[0]
    return sum(1 for _ in _iter_examples([first_shard]))


def _process_shard(task: tuple, cfg: dict) -> tuple[list[dict], int]:
    """Worker: convert one TFRecord shard, writing records to their global zarr indices.

    Each record maps to a distinct global index (``gstart + j``); with ``chunk_size=1`` every
    write is a separate chunk object, so concurrent workers never touch the same chunk. Returns
    ``(coords_rows, n_mismatches)``. Raises if the shard holds a different number of records than
    its expected bed slice -- **too few** (short/missing shard) or, unless ``cfg["allow_extra"]``
    (the ``limit`` test path), **too many** (extra/duplicate record) -- either of which would
    misalign the arrays.
    """
    import zarr as _zarr
    from pyfaidx import Fasta as _Fasta

    shard_path, fold_label, gstart, chroms, starts, ends, verify = task
    spec = SOURCE_SPECS[cfg["source"]]
    root = _zarr.open_group(cfg["zarr_root"], mode="r+")
    g = root[cfg["species"]]
    seq_arr, tgt_arr = g["seq"], g["target"]
    fa = _Fasta(cfg["fasta_path"]) if cfg["fasta_path"] else None
    input_length, tfr_seq_length = cfg["input_length"], cfg["tfr_seq_length"]
    target_bins, bin_size = cfg["target_bins"], cfg["bin_size"]
    num_targets, tdt = cfg["num_targets"], cfg["target_dtype"]

    rows: list[dict] = []
    mism = n = 0
    examples = _iter_examples([shard_path])
    for seq_raw, tgt_raw in examples:
        chrom, start, end = str(chroms[n]), int(starts[n]), int(ends[n])
        target = decode_target(tgt_raw, target_bins, num_targets)
        stored_idx, lp, rp, wlp, wrp = _stored_seq_and_pads(
            fa, spec, seq_raw, chrom, start, end, input_length, tfr_seq_length, cfg["shift_pad"]
        )
        n_left_invalid, n_right_invalid = _target_invalid_counts(lp, rp, input_length, target_bins, bin_size)
        if verify and n == 0 and fa is not None:
            if not _verify_record(fa, spec, seq_raw, tfr_seq_length, chrom, start, end, input_length):
                mism += 1
        if n == 0:
            invalidate_validation(root)
        seq_arr[gstart + n] = stored_idx
        tgt_arr[gstart + n] = np.asarray(target).astype(tdt)
        rows.append(
            {
                "gidx": gstart + n,
                "chromosome": chrom,
                "start": start,
                "end": end,
                "id": f"{chrom}_{start}_{end}",
                "left_pad": int(lp),
                "right_pad": int(rp),
                "wide_left_pad": int(wlp),
                "wide_right_pad": int(wrp),
                "tgt_n_left_invalid": n_left_invalid,
                "tgt_n_right_invalid": n_right_invalid,
                "fold": fold_label,
            }
        )
        n += 1
        if n == len(chroms):
            break
    # too few (short/missing shard) -> raise; too many (extra) -> raise unless limit-truncated
    extra = None if cfg["allow_extra"] else next(examples, None)
    if fa is not None:
        fa.close()
    if n != len(chroms):
        msg = f"{shard_path}: {n} records, expected {len(chroms)} (short/missing shard?)"
        logger.error(msg)
        raise ValueError(msg)
    if extra is not None:
        msg = f"{shard_path}: more than the expected {len(chroms)} records (extra/duplicate record?)"
        logger.error(msg)
        raise ValueError(msg)
    return rows, mism


def _convert_parallel(
    out_zarr,
    species_name,
    source,
    tfr_dir,
    genome_index,
    bed,
    bed_labels,
    offsets,
    split_map,
    rps,
    input_length,
    tfr_seq_length,
    target_bins,
    bin_size,
    num_targets,
    target_dtype,
    fasta_path,
    n_workers,
    verify_every,
    shift_pad=0,
    limit=None,
) -> tuple[list[dict], int]:
    """Dispatch one worker per shard across a process pool; return (coords_rows, mismatches).

    Shard *i* of a fold starts at within-fold offset ``i * rps`` (records/shard is constant),
    so each shard's global index range is exact without a counting pass.
    """
    cfg = {
        "zarr_root": str(out_zarr),
        "species": species_name,
        "source": source,
        "input_length": input_length,
        "tfr_seq_length": tfr_seq_length,
        "target_bins": target_bins,
        "bin_size": bin_size,
        "num_targets": num_targets,
        "target_dtype": target_dtype,
        "fasta_path": str(fasta_path) if fasta_path else None,
        "shift_pad": shift_pad,
        "allow_extra": limit is not None,  # `limit` deliberately truncates a shard's bed slice
    }
    verify_stride = max(1, verify_every // rps) if verify_every else 0
    tasks = []
    for label in bed_labels:
        sub = bed[bed["split_label"] == label].reset_index(drop=True)
        base = offsets[label]
        for i, shard in enumerate(_list_shards(tfr_dir, label, genome_index)):
            within = i * rps
            if within >= len(sub) or (limit is not None and base + within >= limit):
                break
            count = min(rps, len(sub) - within)
            if limit is not None:
                count = min(count, limit - (base + within))
            sl = sub.iloc[within : within + count]
            verify = bool(verify_stride) and (i % verify_stride == 0)
            tasks.append(
                (
                    shard,
                    label,
                    base + within,
                    sl["chrom"].tolist(),
                    sl["start"].to_numpy(),
                    sl["end"].to_numpy(),
                    verify,
                )
            )

    logger.info(f"[{species_name}] {len(tasks)} shards across {n_workers} workers")
    worker = functools.partial(_process_shard, cfg=cfg)
    rows_all: list[dict] = []
    mism = 0
    with mp.get_context("spawn").Pool(n_workers) as pool:
        for k, (rows, m) in enumerate(pool.imap_unordered(worker, tasks)):
            rows_all.extend(rows)
            mism += m
            if (k + 1) % 200 == 0:
                logger.info(f"[{species_name}] {k + 1}/{len(tasks)} shards done")
    rows_all.sort(key=lambda r: r["gidx"])
    for r in rows_all:
        r["split"] = split_map[r["fold"]]
    return rows_all, mism
