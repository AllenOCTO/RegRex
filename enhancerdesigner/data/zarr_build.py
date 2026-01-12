import multiprocessing as mp
import time
from pathlib import Path
from typing import Literal
from warnings import deprecated

import hydra
import numpy as np
import pandas as pd
import pyBigWig
import zarr
from omegaconf import DictConfig, OmegaConf
from pyfaidx import Fasta
from zarr.codecs import Blosc

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, show_stats=False, level="DEBUG")

logger.info("zarr_build starting...")

# Use enformer-style encoding: A=0, C=1, G=2, T=3, N=4, .=special padding
NUC2IDX = str.maketrans(
    "ACGTNacgtn.", "0123401234/"
)  # with the integer & substracktin ord('0') it becomes 0-4 and -1 for padding


__all__ = [
    "seq_to_indices",
    "to_one_hot",
    "adjust_window_to_length",
    "bigwig_bins_strict",
    "bigwig_bins_intervals",
    "read_bigwig_for_windows",
    "load_chromosome_mapping",
    "translate_chromosome_name",
    "write_species",
    "build_from_cfg",
]


def load_chromosome_mapping(mapping_file: str | None) -> dict:
    """
    Load chromosome name mapping from a TSV file. This is a workaround for
    inconsistent chromosome naming conventions across different data sources.

    Args:
        mapping_file: Path to TSV file with columns: old_name, new_name

    Returns:
        dict: Mapping from old chromosome names to new names
    """
    if mapping_file is None:
        return {}

    mapping_path = Path(mapping_file)
    if not mapping_path.exists():
        logger.warning(f"Chromosome mapping file not found: {mapping_file}")
        return {}

    logger.info(f"Loading chromosome mapping from: {mapping_file}")
    mapping_df = pd.read_csv(mapping_path, sep="\t", header=None, names=["old_name", "new_name"])

    # Create bidirectional mapping (old->new and new->old)
    mapping = {}
    for _, row in mapping_df.iterrows():
        old_name = str(row["old_name"]).strip()
        new_name = str(row["new_name"]).strip()
        mapping[old_name] = new_name
        # Also add reverse mapping for flexibility
        mapping[new_name] = new_name  # Identity mapping for already-translated names

    logger.info(f"Loaded {len(mapping_df)} chromosome name mappings")
    return mapping


def translate_chromosome_name(chrom: str, mapping: dict, try_variants: bool = True) -> str:
    """
    Translate chromosome name using provided mapping.
    Also tries chr/nochr variants if direct lookup fails.

    Args:
        chrom: Original chromosome name
        mapping: Dictionary mapping old names to new names
        try_variants: If True, try chr/nochr variants

    Returns:
        str: Translated chromosome name, or original if no mapping found
    """
    if not mapping:
        return chrom

    # Direct lookup
    if chrom in mapping:
        return mapping[chrom]

    # Try chr/nochr variants
    if try_variants:
        if chrom.startswith("chr"):
            alt = chrom[3:]
            if alt in mapping:
                return mapping[alt]
        else:
            alt = f"chr{chrom}"
            if alt in mapping:
                return mapping[alt]

    # No mapping found, return original
    return chrom


def seq_to_indices(seq: str) -> np.ndarray:
    """Convert sequence string to indices. '.' maps to -1 for special padding."""
    return np.frombuffer(seq.translate(NUC2IDX).encode(), dtype=np.uint8).astype(np.int8) - ord("0")


def to_one_hot(idx: np.ndarray) -> np.ndarray:
    """
    Convert indices to one-hot, enformer-style:
    - A,C,G,T: standard one-hot [1,0,0,0], [0,1,0,0], etc.
    - N (idx=4): [0,0,0,0]
    - . (idx=5 or -1): [0.25,0.25,0.25,0.25] for padding


    Returns [L,4] array
    """
    oh = np.zeros((len(idx), 4), dtype=np.float32)

    # Standard bases (0-3)
    mask_acgt = (idx >= 0) & (idx < 4)
    oh[mask_acgt] = np.eye(4, dtype=np.float32)[idx[mask_acgt]]

    # N's remain [0,0,0,0]

    # Padding dots become uniform
    mask_pad = (idx > 4) | (idx < 0)
    oh[mask_pad] = 0.25

    return oh


def adjust_window_to_length(chrom: str, start: int, end: int, L: int, chrom_length: int):
    """
    Adjust a window to exactly length L by cropping or extending.
    If extension goes beyond chromosome boundaries, recenter and pad with '.' or 'N'.

    Strategy:
    - If chromosome is long enough: use '.' padding (enformer-style boundary padding)
    - If chromosome is too short: use 'N' padding (missing data)

    Returns:
        tuple: (new_start, new_end, left_pad, right_pad, success)
            left_pad, right_pad: number of bases to pad on each side
            success: False if window cannot be properly created
    """
    current_length = end - start

    # If already correct length, return as-is
    if current_length == L:
        return start, end, 0, 0, True

    # Calculate center of current window
    center = (start + end) // 2

    # Calculate desired start and end centered on current window
    half_L = L // 2
    new_start = center - half_L
    new_end = new_start + L

    left_pad = 0
    right_pad = 0

    # Check if we go beyond chromosome boundaries
    if new_start < 0:
        # Need left padding
        left_pad = -new_start
        new_start = 0

        # Adjust end to ensure we have exactly L positions
        available_bases = chrom_length - new_start
        if available_bases < L - left_pad:
            right_pad = L - left_pad - available_bases
            new_end = chrom_length
        else:
            new_end = new_start + (L - left_pad)

    elif new_end > chrom_length:
        # Need right padding
        right_pad = new_end - chrom_length
        new_end = chrom_length

        # Adjust start to ensure we have exactly L positions
        available_bases = new_end - 0
        if available_bases < L - right_pad:
            left_pad = L - right_pad - available_bases
            new_start = 0
        else:
            new_start = new_end - (L - right_pad)

    # Final validation
    actual_length = (new_end - new_start) + left_pad + right_pad
    if actual_length != L:
        logger.warning(f"Window {chrom}:{start}-{end} adjustment failed: got length {actual_length}, expected {L}")
        return start, end, 0, 0, False

    return new_start, new_end, left_pad, right_pad, True


def bigwig_bins_intervals(
    bw: pyBigWig.pyBigWig,
    chrom: str,
    start: int,
    end: int,
    T: int,
    agg_name: Literal["mean", "sum", "max", "min", "cov"],
    require_chrom: bool = True,
) -> np.ndarray:
    """
    Bin sparse bigWig signal into T equal-width bins over [start, end).

    Key semantics (designed for ML targets):
      - Missing data is treated as 0 (gaps in bigWig contribute 0).
      - Uses bw.intervals(...) instead of bw.stats(...), avoiding None-heavy behavior on sparse tracks.
      - For sum/mean: accumulates area under the curve (value * bp overlap).
        * sum: returns area per bin
        * mean: returns average value per base in bin (area / bin_size)
      - For max/min: returns max/min value of any interval overlapping the bin (0 if none).
      - For cov: returns fraction of bases in bin that are covered by any interval (0..1), ignoring values.

    Args:
      bw: open pyBigWig handle
      chrom: contig name
      start/end: 0-based half-open window
      T: number of bins (must evenly divide window length)
      agg_name: "mean" | "sum" | "max" | "min" | "cov"
      require_chrom: if False, missing contig returns zeros

    Returns:
      np.ndarray shape (T,), dtype float32
    """
    if agg_name not in ("mean", "sum", "max", "min", "cov"):
        raise ValueError(f"Unsupported agg_name '{agg_name}'")

    # Validate contig present, with chr<->nochr fallback
    chroms = bw.chroms()
    if chrom not in chroms:
        alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
        if alt in chroms:
            chrom = alt
        elif require_chrom:
            raise ValueError(f"bigWig missing contig '{chrom}' (and alt '{alt}')")
        else:
            logger.warning(
                f"bigWig missing contig '{chrom}' (and alt '{alt}') - returning zeros for {T} bins. "
                "This may indicate a chromosome name mismatch or missing data."
            )
            return np.zeros(T, dtype=np.float32)

    chrom_len = chroms[chrom]
    if not (0 <= start < end <= chrom_len):
        raise ValueError(
            f"Invalid interval for {chrom}: start={start}, end={end}, chromLen={chrom_len} "
            "(must satisfy 0 <= start < end <= chromLen)"
        )

    L = end - start
    if L % T != 0:
        raise ValueError(f"Window length {L} not divisible by T={T}")
    bin_size = L // T

    # Fast path: if no intervals at all, return zeros
    ivals = bw.intervals(chrom, start, end)
    if ivals is None:
        return np.zeros(T, dtype=np.float32)

    if agg_name in ("sum", "mean"):
        out = np.zeros(T, dtype=np.float32)

        for s, e, v in ivals:
            # Clamp to [start,end)
            s = max(int(s), start)
            e = min(int(e), end)
            if e <= s:
                continue
            v = float(v)

            b0 = (s - start) // bin_size
            b1 = (e - start - 1) // bin_size

            if b0 == b1:
                out[b0] += v * (e - s)
            else:
                # left partial
                left_end = start + (b0 + 1) * bin_size
                out[b0] += v * (left_end - s)

                # middle full bins
                if b1 > b0 + 1:
                    out[b0 + 1 : b1] += v * bin_size

                # right partial
                right_start = start + b1 * bin_size
                out[b1] += v * (e - right_start)

        if agg_name == "mean":
            out /= float(bin_size)

        return out.astype(np.float32)

    if agg_name == "cov":
        # coverage fraction per bin (0..1), irrespective of value
        covered_bp = np.zeros(T, dtype=np.float32)

        for s, e, _v in ivals:
            s = max(int(s), start)
            e = min(int(e), end)
            if e <= s:
                continue

            b0 = (s - start) // bin_size
            b1 = (e - start - 1) // bin_size

            if b0 == b1:
                covered_bp[b0] += e - s
            else:
                left_end = start + (b0 + 1) * bin_size
                covered_bp[b0] += left_end - s

                if b1 > b0 + 1:
                    covered_bp[b0 + 1 : b1] += bin_size

                right_start = start + b1 * bin_size
                covered_bp[b1] += e - right_start

        # Convert bp covered to fraction
        out = np.clip(covered_bp / float(bin_size), 0.0, 1.0)
        return out.astype(np.float32)

    # max/min
    # NOTE: For sparse tracks where gaps mean "no signal", returning 0 when no overlap is intentional.
    if agg_name == "max":
        out = np.zeros(T, dtype=np.float32)
        has = np.zeros(T, dtype=bool)
        for s, e, v in ivals:
            s = max(int(s), start)
            e = min(int(e), end)
            if e <= s:
                continue
            v = float(v)
            b0 = (s - start) // bin_size
            b1 = (e - start - 1) // bin_size
            # mark all bins touched
            has[b0 : b1 + 1] = True
            out[b0 : b1 + 1] = np.maximum(out[b0 : b1 + 1], v)
        # bins with no intervals stay 0
        return out.astype(np.float32)

    if agg_name == "min":
        # Initialize to +inf, then set to 0 where no overlap
        out = np.full(T, np.inf, dtype=np.float32)
        has = np.zeros(T, dtype=bool)
        for s, e, v in ivals:
            s = max(int(s), start)
            e = min(int(e), end)
            if e <= s:
                continue
            v = float(v)
            b0 = (s - start) // bin_size
            b1 = (e - start - 1) // bin_size
            has[b0 : b1 + 1] = True
            out[b0 : b1 + 1] = np.minimum(out[b0 : b1 + 1], v)
        out[~has] = 0.0
        return out.astype(np.float32)

    raise RuntimeError("Unreachable")


@deprecated("Use bigwig_bins_intervals() instead for reliable sparse bigWig handling.")
def bigwig_bins_strict(
    bw: pyBigWig.pyBigWig,
    chrom: str,
    start: int,
    end: int,
    T: int,
    agg_name: Literal["mean", "sum", "max", "min", "cov"],
    require_chrom=True,
) -> np.ndarray:
    """
    DEPRECATED: Use bigwig_bins_intervals() instead for reliable sparse bigWig handling.

    This function is kept for backward compatibility but now delegates to
    bigwig_bins_intervals() which uses interval-based binning instead of bw.stats().
    """
    return bigwig_bins_intervals(bw, chrom, start, end, T, agg_name, require_chrom)


def read_bigwig_for_windows(
    bw_path: Path | str,
    chroms: list[str],
    starts: list[int],
    ends: list[int],
    left_pads: list[int],
    right_pads: list[int],
    T: int,
    L: int,
    agg_name: Literal["mean", "sum", "max", "min", "cov"],
) -> np.ndarray:
    """
    Read a single bigwig file for a batch of windows.
    Designed to be called in parallel via multiprocessing.

    Args:
        bw_path: Path to the bigwig file.
        chroms: List of chromosome names.
        starts: List of start positions.
        ends: List of end positions.
        left_pads: List of left padding values.
        right_pads: List of right padding values.
        T: Number of bins.
        L: Length of the window.
        agg_name: Aggregation method ("mean", "sum", "max", "min", "cov").

    Returns:
        np.ndarray: targets of shape (n_windows, T)
    """

    # Open bigwig
    bw = pyBigWig.open(bw_path)

    n_windows = len(chroms)
    targets = np.zeros((n_windows, T), dtype=np.float32)

    for k in range(n_windows):
        c = chroms[k]
        s = int(starts[k])
        e = int(ends[k])
        lpad = int(left_pads[k])
        rpad = int(right_pads[k])

        try:
            vals = bigwig_bins_intervals(bw, c, s, e, T, agg_name=agg_name, require_chrom=False)

            # If we have padding, zero out bins for padded regions
            if lpad > 0 or rpad > 0:
                left_frac = lpad / L
                right_frac = rpad / L

                left_bins = int(np.round(left_frac * T))
                right_bins = int(np.round(right_frac * T))

                if left_bins > 0:
                    vals[:left_bins] = 0
                if right_bins > 0:
                    vals[-right_bins:] = 0

            targets[k] = vals

        except Exception as e:
            msg = f"Error reading bigwig '{bw_path}' for window {c}:{s}-{e}: {e}"
            logger.error(msg)
            pass

    bw.close()
    return targets


def write_species(
    root: zarr.Group,
    name: str,
    fasta_path: str,
    bed_path: str,
    bigwigs: dict,
    L: int,  # length of the window
    bin_size: int,  # size of each bin
    B: int,  # batch size
    tables_dir: Path,
    agg_name: Literal["mean", "sum", "max", "min", "cov"] = "mean",
    store_seq_onehot: bool = False,
    n_workers: int = 1,
    chrom_mapping: dict | None = None,
    alignment_dir: Path | None = None,
    other_species: list[str] | None = None,
):
    logger.debug(f"[{name}] loading BED: {bed_path}")
    # use only first 3 columns
    windows = pd.read_csv(bed_path, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"])
    if windows.empty:
        msg = f"[{name}] no windows in {bed_path}"
        logger.error(msg)
        raise ValueError(msg)

    # Open FASTA to get chromosome lengths
    logger.debug(f"[{name}] opening FASTA: {fasta_path}")
    fa = Fasta(fasta_path)

    # Build chromosome length dict (handling chr/nochr variants)
    chrom_lengths = {}
    for chrom_name in fa.keys():
        chrom_lengths[chrom_name] = len(fa[chrom_name])

    # Adjust windows and track which are valid
    adjusted_windows = []
    filtered_count = 0

    # check if the sequence is divisible by bin_size
    if L % bin_size != 0:
        msg = f"[{name}] window length L={L} is not divisible by bin_size={bin_size}"
        logger.error(msg)
        raise ValueError(msg)

    T = L // bin_size

    for _, row in windows.iterrows():
        chrom, start, end = str(row["chrom"]), int(row["start"]), int(row["end"])

        # Translate chromosome name if mapping provided
        translated_chrom = translate_chromosome_name(chrom, chrom_mapping or {})

        # Get chromosome length (try translated name and chr/nochr variants)
        chrom_len = None
        actual_chrom = translated_chrom
        if translated_chrom in chrom_lengths:
            chrom_len = chrom_lengths[translated_chrom]
        else:
            alt = translated_chrom[3:] if translated_chrom.startswith("chr") else f"chr{translated_chrom}"
            if alt in chrom_lengths:
                chrom_len = chrom_lengths[alt]
                actual_chrom = alt

        if chrom_len is None:
            logger.warning(
                f"[{name}] Skipping window {chrom}:{start}-{end} "
                f"(translated to {translated_chrom}) - chromosome not in FASTA"
            )
            filtered_count += 1
            continue

        # Adjust window to exact length L
        new_start, new_end, left_pad, right_pad, success = adjust_window_to_length(
            actual_chrom, start, end, L, chrom_len
        )

        if not success:
            filtered_count += 1
            continue

        adjusted_windows.append(
            {"chrom": actual_chrom, "start": new_start, "end": new_end, "left_pad": left_pad, "right_pad": right_pad}
        )

    if filtered_count > 0:
        logger.info(f"[{name}] Filtered out {filtered_count} windows that couldn't be adjusted")

    if not adjusted_windows:
        msg = f"[{name}] no valid windows after adjustment"
        logger.error(msg)
        raise ValueError(msg)

    # Create adjusted dataframe
    windows_df = pd.DataFrame(adjusted_windows)
    chroms = windows_df["chrom"].tolist()
    starts = windows_df["start"].values
    ends = windows_df["end"].values
    left_pads = windows_df["left_pad"].values
    right_pads = windows_df["right_pad"].values

    N, F = len(windows_df), len(bigwigs)
    logger.debug(f"[{name}] N={N} windows, L={L}, T={T}, F={F}, batch={B}, workers={n_workers}, agg={agg_name}")

    celltype_names = list(bigwigs.keys())  # Preserves dict order (Python 3.7+)
    logger.debug(f"[{name}] Cell types (n={F}): {', '.join(celltype_names)}")

    # zarr v3 arrays
    g = root.require_group(name)
    comp = Blosc(cname="zstd", clevel=5, shuffle=2)

    seq_shape: tuple[int, ...] = (N, L, 4) if store_seq_onehot else (N, L)
    seq_chunks: tuple[int, ...] = (B, L, 4) if store_seq_onehot else (B, L)
    seq_dtype = "float32" if store_seq_onehot else "int8"  # signed 8-bit for indices to allow -1 padding

    # Remove existing datasets if present
    if "seq" in g:
        del g["seq"]
    if "target" in g:
        del g["target"]
    if "similarity" in g:
        del g["similarity"]
    if "id" in g:
        del g["id"]

    id_list = [f"{c}_{s}_{e}" for c, s, e in zip(chroms, starts, ends, strict=False)]
    max_len_id = 100
    # check if max_len_id is sufficient
    actual_max_len_id = max(len(id_str) for id_str in id_list)
    if actual_max_len_id > max_len_id:
        max_len_id = actual_max_len_id
        logger.warning(f"[{name}] Increasing max_len_id to {max_len_id} to accommodate longest ID")

    seq_arr = g.create_array("seq", shape=seq_shape, chunks=seq_chunks, dtype=seq_dtype, compressor=comp)
    tgt_arr = g.create_array("target", shape=(N, T, F), chunks=(B, T, min(512, F)), dtype="float32", compressor=comp)

    tgt_arr.attrs["celltype_names"] = celltype_names
    tgt_arr.attrs["n_celltypes"] = F

    g.attrs["celltype_names"] = celltype_names
    g.attrs["n_celltypes"] = len(celltype_names)

    logger.debug(f"[{name}] Starting processing with {n_workers} workers")

    try:
        for i in range(0, N, B):
            batch_start = time.time()
            j = min(i + B, N)
            b = j - i

            # Sequences (single-threaded, fast enough)
            seq_time_start = time.time()
            if store_seq_onehot:
                seq_batch = np.zeros((b, L, 4), dtype=np.float32)
            else:
                seq_batch = np.zeros((b, L), dtype=np.uint8)

            for k in range(b):
                c = chroms[i + k]
                s = int(starts[i + k])
                e = int(ends[i + k])
                lpad = int(left_pads[i + k])
                rpad = int(right_pads[i + k])

                try:
                    sseq = str(fa[c][s:e].seq)
                except KeyError:
                    msg = f"[{name}] FASTA missing contig '{c}'"
                    logger.error(msg)
                    raise ValueError(msg)

                chrom_len = chrom_lengths[c]
                # when chromosome is shorter than L, use N padding
                # otherwise use . padding (i.e., when window is at chrom ends)
                use_n_padding = s == 0 and e == chrom_len and (lpad > 0 or rpad > 0)
                pad_char = "N" if use_n_padding else "."

                if lpad > 0 or rpad > 0:
                    sseq = (pad_char * lpad) + sseq + (pad_char * rpad)

                if len(sseq) != L:
                    msg = f"[{name}] Length mismatch for {c}:{s}-{e}: got {len(sseq)}, expected {L}"
                    logger.error(msg)
                    raise ValueError(msg)

                if store_seq_onehot:
                    seq_indices = seq_to_indices(sseq)
                    seq_batch[k] = to_one_hot(seq_indices)
                else:
                    seq_batch[k] = seq_to_indices(sseq)

            seq_time = time.time() - seq_time_start

            # BigWigs (parallelized)
            bw_time_start = time.time()

            batch_chroms = chroms[i:j]
            batch_starts = starts[i:j]
            batch_ends = ends[i:j]
            batch_lpads = left_pads[i:j]
            batch_rpads = right_pads[i:j]

            # Prepare args for parallel workers
            bw_paths = list(bigwigs.values())
            worker_args = [
                (bw_path, batch_chroms, batch_starts, batch_ends, batch_lpads, batch_rpads, T, L, agg_name)
                for bw_path in bw_paths
            ]

            # Read all bigwigs in parallel
            if n_workers > 1:
                with mp.Pool(processes=n_workers) as pool:
                    results = pool.starmap(read_bigwig_for_windows, worker_args)
            else:
                # Single-threaded fallback
                results = [read_bigwig_for_windows(*args) for args in worker_args]

            # Assemble results
            tgt_batch = np.zeros((b, T, F), dtype=np.float32)

            for f_idx, targets in enumerate(results):
                tgt_batch[:, :, f_idx] = targets

            bw_time = time.time() - bw_time_start

            # Write
            write_time_start = time.time()
            seq_arr[i:j] = seq_batch
            tgt_arr[i:j] = tgt_batch
            write_time = time.time() - write_time_start

            batch_time = time.time() - batch_start

            if ((i // B) % 1) == 0:  # Log every batch
                logger.debug(
                    f"[{name}] wrote {j}/{N} "
                    f"(total:{batch_time:.1f}s = seq:{seq_time:.1f}s + bw:{bw_time:.1f}s + write:{write_time:.1f}s)"
                )
    finally:
        fa.close()

    # coords/ids parquet
    tables_dir.mkdir(parents=True, exist_ok=True)
    coords = pd.DataFrame(
        {
            "chrom": chroms,
            "start": starts,
            "end": ends,
            "id": [f"{c}_{s}_{e}" for c, s, e in zip(chroms, starts, ends, strict=False)],
            "left_pad": left_pads,
            "right_pad": right_pads,
        }
    )
    output_coords = tables_dir / f"{name}_coords.parquet"
    coords.to_parquet(output_coords, index=False)
    logger.info(f"[{name}] wrote {output_coords}")

    # Add ID array to zarr to match coords for data verification whenever subsetting & potentially plotting
    id_arr = g.create_array(
        "id",
        shape=(N,),
        chunks=(B,),
        dtype=f"U{max_len_id}",
        compressor=comp,
    )
    id_arr[:] = np.array(id_list, dtype=f"U{max_len_id}")
    id_arr.attrs["description"] = "Window identifiers matching coords.parquet"
    logger.info(f"[{name}] Added id array: shape={id_arr.shape}")

    if alignment_dir and other_species:
        logger.info(f"[{name}] Adding cross-species similarity...")

        # Initialize similarity matrix
        n_other = len(other_species)
        similarity_matrix = np.zeros((N, n_other), dtype=np.float32)

        # Build mapping from window_id to zarr index
        window_to_idx = {row["id"]: idx for idx, row in coords.iterrows()}

        # Load alignment CSVs for each target species
        for target_idx, target_sp in enumerate(other_species):
            csv_file = alignment_dir / f"{name}_to_{target_sp}_paired_aligned_bp_best_only.csv"

            if not csv_file.exists():
                logger.warning(f"[{name}] Missing alignment CSV: {csv_file}")
                continue

            logger.debug(f"[{name}]   Loading {csv_file.name}...")
            align_df = pd.read_csv(csv_file)

            matched = 0
            for _, row in align_df.iterrows():
                source_window = row["source_window"]

                # If this species has chromosome mapping, the source_window
                # will have HAL names but coords has FASTA names
                # So we need to remap source_window to match coords
                if chrom_mapping:
                    parts = source_window.rsplit("_", 2)
                    if len(parts) == 3:
                        chrom, start, end = parts[0], parts[1], parts[2]
                        mapped_chrom = translate_chromosome_name(chrom, chrom_mapping)
                        source_window = f"{mapped_chrom}_{start}_{end}"

                # Look up zarr index
                if source_window in window_to_idx:
                    zarr_idx = window_to_idx[source_window]
                    similarity_matrix[zarr_idx, target_idx] = row["aligned_percent"]
                    matched += 1

            # Log statistics
            n_aligned = (similarity_matrix[:, target_idx] > 0).sum()
            mean_sim = (
                similarity_matrix[similarity_matrix[:, target_idx] > 0, target_idx].mean() if n_aligned > 0 else 0
            )
            logger.info(f"[{name}]   → {target_sp}: {n_aligned:,}/{N:,} aligned (mean: {mean_sim:.2f}%)")

        # Create similarity array in zarr
        sim_arr = g.create_array(
            "similarity",
            shape=(N, n_other),
            chunks=(B, n_other),
            dtype="float32",
            compressor=comp,
        )
        sim_arr[:] = similarity_matrix
        sim_arr.attrs["target_species"] = other_species
        sim_arr.attrs["description"] = "Cross-species similarity percentages (aligned_percent from alignments)"
        logger.info(f"[{name}] Added similarity array: shape={sim_arr.shape}")


def build_from_cfg(cfg: dict):
    out_root = Path(cfg["out_zarr"])
    alignment_dir = cfg.get("alignment_dir", None)
    if alignment_dir:
        alignment_dir = Path(alignment_dir)

    root = zarr.open_group(str(out_root), mode="a")
    L = int(cfg["sequence_length"])  # TODO: add validation
    bin_size = int(cfg["bin_size"])  # TODO: add validation
    B = int(cfg.get("batch_size", 64))
    agg_name = str(cfg.get("aggregation_method", "mean"))  # type: ignore
    if agg_name not in ["mean", "sum", "max", "min", "cov"]:
        raise ValueError(f"Invalid aggregation_method: {agg_name}. Must be one of: mean, sum, max, min, cov")
    store_seq_onehot = bool(cfg.get("store_seq_onehot", False))
    n_workers = int(cfg.get("n_workers", 1))

    tables_dir = out_root.parent / "tables"

    for sp, spec in cfg["species"].items():
        # Load species-specific chromosome mapping if provided
        chrom_mapping_file = spec.get("chrom_mapping")
        chrom_mapping = load_chromosome_mapping(chrom_mapping_file)

        other_species = [s for s in cfg["species"] if s != sp] if alignment_dir else None

        write_species(
            root=root,
            name=sp,
            alignment_dir=alignment_dir,
            other_species=other_species,
            fasta_path=spec["fasta"],
            bed_path=spec["bed"],
            bigwigs=spec["bigwigs"],
            L=L,
            bin_size=bin_size,
            B=B,
            tables_dir=tables_dir,
            agg_name=agg_name,  # type: ignore
            store_seq_onehot=store_seq_onehot,
            n_workers=n_workers,
            chrom_mapping=chrom_mapping,
        )


@hydra.main(version_base=None, config_path="../../conf", config_name="data_preprocess")
def main(cfg: DictConfig):
    # Access the preprocess config
    preprocess_cfg = cfg.preprocess

    # Convert to dict if needed (OmegaConf -> dict)
    build_from_cfg(OmegaConf.to_container(preprocess_cfg, resolve=True))
    logger.info("Done.")


if __name__ == "__main__":
    main()
