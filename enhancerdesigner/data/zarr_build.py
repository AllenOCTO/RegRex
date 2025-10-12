import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig
import zarr
from pyfaidx import Fasta
from zarr.codecs import Blosc

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, show_stats=False, level="DEBUG")

logger.info("zarr_build starting...")

# Use enformer-style encoding: A=0, C=1, G=2, T=3, N=4, .=special padding
NUC2IDX = str.maketrans("ACGTNacgtn.", "01234012345")

__all__ = [
    "seq_to_indices",
    "to_one_hot",
    "adjust_window_to_length",
    "choose_agg",
    "bigwig_bins_strict",
    "write_species",
    "build_from_cfg",
]


def seq_to_indices(seq: str) -> np.ndarray:
    """Convert sequence string to indices. '.' maps to 5 for special padding."""
    return np.frombuffer(seq.translate(NUC2IDX).encode(), dtype=np.uint8) - ord("0")


def to_one_hot(idx: np.ndarray, vocab=6) -> np.ndarray:
    """
    Convert indices to one-hot, enformer-style:
    - A,C,G,T: standard one-hot [1,0,0,0], [0,1,0,0], etc.
    - N (idx=4): [0,0,0,0]
    - . (idx=5): [0.25,0.25,0.25,0.25] for padding

    Returns [L,4] array
    """
    oh = np.zeros((len(idx), 4), dtype=np.float32)

    # Standard bases (0-3)
    mask_acgt = idx < 4
    oh[mask_acgt] = np.eye(4, dtype=np.float32)[idx[mask_acgt]]

    # N's remain [0,0,0,0]

    # Padding dots become uniform
    mask_pad = idx == 5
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


def choose_agg(agg: str):
    agg = agg.lower()
    if agg == "mean":
        return np.nanmean
    if agg == "sum":
        return np.nansum
    if agg == "median":
        return np.nanmedian
    msg = f"Unsupported agg '{agg}'. Use one of: mean, sum, median."
    logger.error(msg)
    raise ValueError(msg)


def bigwig_bins_strict(bw: pyBigWig.pyBigWig, chrom: str, start: int, end: int, T: int, agg, require_chrom=True):
    # validate contig present
    chroms = bw.chroms()
    if chrom not in chroms:
        # try chr<->nochr remap
        alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
        if alt in chroms:
            chrom = alt
        elif require_chrom:
            msg = f"bigWig missing contig '{chrom}' (and alt '{alt}')"
            logger.error(msg)
            raise ValueError(msg)
        else:
            return np.full(T, np.nan, dtype=np.float32), np.zeros(T, dtype=np.float32)

    clen = chroms[chrom]
    if not (0 <= start < end <= clen):
        msg = (
            f"Invalid interval for {chrom}: start={start}, end={end}, chromLen={clen} "
            "(must satisfy 0 <= start < end <= chromLen)"
        )
        logger.error(msg)
        raise ValueError(msg)

    # fast bin means via stats; for sum/median we'll approximate from means
    vals = np.array(bw.stats(chrom, start, end, nBins=T, type="mean"), dtype=object)
    vals = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float32)
    mask = (~np.isnan(vals)).astype(np.float32)

    if agg is np.nanmean:
        out = np.nan_to_num(vals)
    elif agg is np.nansum:
        # sum ≈ mean * bin_size
        bin_size = (end - start) // T
        out = np.nan_to_num(vals) * float(bin_size)
    elif agg is np.nanmedian:
        # median ≈ mean fallback (exact median would need per-base fetch -> slow)
        out = np.nan_to_num(vals)
    else:
        out = np.nan_to_num(vals)

    return out.astype(np.float32), mask


def write_species(
    root: zarr.Group,
    name: str,
    fasta_path: str,
    bed_path: str,
    bigwigs: dict,
    L: int,
    T: int,
    B: int,
    tables_dir: Path,
    agg: str = "mean",
    store_seq_onehot: bool = False,
):
    logger.debug(f"[{name}] loading BED: {bed_path}")
    windows = pd.read_csv(bed_path, sep="\t", header=None, names=["chrom", "start", "end"])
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

    for idx, row in windows.iterrows():
        chrom, start, end = str(row["chrom"]), int(row["start"]), int(row["end"])

        # Get chromosome length (try chr/nochr variants)
        chrom_len = None
        actual_chrom = chrom
        if chrom in chrom_lengths:
            chrom_len = chrom_lengths[chrom]
        else:
            alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
            if alt in chrom_lengths:
                chrom_len = chrom_lengths[alt]
                actual_chrom = alt

        if chrom_len is None:
            logger.warning(f"[{name}] Skipping window {chrom}:{start}-{end} - chromosome not in FASTA")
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
    logger.debug(f"[{name}] N={N} windows, L={L}, T={T}, F={F}, batch={B}, agg={agg}")

    # zarr v3 arrays
    g = root.require_group(name)
    comp = Blosc(cname="zstd", clevel=5, shuffle=2)

    if store_seq_onehot:
        seq_shape = (N, L, 4)
        seq_dtype = "float32"  # Changed to float32 for enformer-style padding
        seq_chunks = (B, L, 4)
    else:
        seq_shape = (N, L)
        seq_dtype = "uint8"
        seq_chunks = (B, L)

    # Use create instead of require_dataset to avoid shape mismatch issues
    # Remove existing dataset if present
    if "seq" in g:
        del g["seq"]
    if "target" in g:
        del g["target"]
    if "mask" in g:
        del g["mask"]

    seq_arr = g.create_dataset("seq", shape=seq_shape, chunks=seq_chunks, dtype=seq_dtype, compressors=[comp])
    tgt_arr = g.create_dataset(
        "target", shape=(N, T, F), chunks=(B, T, min(512, F)), dtype="float32", compressors=[comp]
    )
    msk_arr = g.create_dataset("mask", shape=(N, T, F), chunks=(B, T, min(512, F)), dtype="float32", compressors=[comp])

    # inputs
    logger.debug(f"[{name}] opening bigWigs")
    bws = {ct: pyBigWig.open(p) for ct, p in bigwigs.items()}
    agg_fn = choose_agg(agg)

    try:
        for i in range(0, N, B):
            j = min(i + B, N)
            b = j - i

            # sequences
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

                # Extract sequence from FASTA
                try:
                    sseq = str(fa[c][s:e].seq)
                except KeyError:
                    msg = f"[{name}] FASTA missing contig '{c}'"
                    logger.error(msg)
                    raise ValueError(msg)

                # Determine padding character based on total chromosome coverage
                # If we have the full chromosome and still need padding, it's truly missing data (use N)
                # If we're just at boundaries, use enformer-style padding (.)
                chrom_len = chrom_lengths[c]
                use_n_padding = s == 0 and e == chrom_len and (lpad > 0 or rpad > 0)
                pad_char = "N" if use_n_padding else "."

                # Add padding
                if lpad > 0 or rpad > 0:
                    sseq = (pad_char * lpad) + sseq + (pad_char * rpad)

                if len(sseq) != L:
                    msg = (
                        f"[{name}] Length mismatch for {c}:{s}-{e} "
                        f"(lpad={lpad}, rpad={rpad}): got {len(sseq)}, expected {L}"
                    )
                    logger.error(msg)
                    raise ValueError(msg)

                # Convert to indices or one-hot
                if store_seq_onehot:
                    seq_indices = seq_to_indices(sseq)
                    seq_batch[k] = to_one_hot(seq_indices)
                else:
                    seq_batch[k] = seq_to_indices(sseq)

            # targets & masks
            tgt_batch = np.zeros((b, T, F), dtype=np.float32)
            msk_batch = np.zeros((b, T, F), dtype=np.float32)

            for f_idx, (ct_name, bw) in enumerate(bws.items()):
                for k in range(b):
                    c = chroms[i + k]
                    s = int(starts[i + k])
                    e = int(ends[i + k])
                    lpad = int(left_pads[i + k])
                    rpad = int(right_pads[i + k])

                    try:
                        vals, msk = bigwig_bins_strict(bw, c, s, e, T, agg_fn, require_chrom=False)

                        # If we have padding, zero out bins for padded regions
                        if lpad > 0 or rpad > 0:
                            # Calculate which bins correspond to padded regions
                            # Bins are evenly distributed across L, so:
                            # - left_pad bases correspond to first (left_pad/L * T) bins
                            # - right_pad bases correspond to last (right_pad/L * T) bins

                            left_frac = lpad / L
                            right_frac = rpad / L

                            left_bins = int(np.round(left_frac * T))
                            right_bins = int(np.round(right_frac * T))

                            if left_bins > 0:
                                vals[:left_bins] = 0
                                msk[:left_bins] = 0
                            if right_bins > 0:
                                vals[-right_bins:] = 0
                                msk[-right_bins:] = 0

                    except Exception as ex:
                        msg = f"[{name}] bigWig '{ct_name}' failed at {c}:{s}-{e}: {ex}"
                        logger.warning(msg)

                    tgt_batch[k, :, f_idx] = vals
                    msk_batch[k, :, f_idx] = msk

            # write
            seq_arr[i:j] = seq_batch
            tgt_arr[i:j] = tgt_batch
            msk_arr[i:j] = msk_batch

            if ((i // B) % 10) == 0:
                logger.info(f"[{name}] wrote {j}/{N}")
    finally:
        for bw in bws.values():
            bw.close()
        fa.close()

    # coords/ids parquet
    tables_dir.mkdir(parents=True, exist_ok=True)
    coords = pd.DataFrame(
        {
            "chrom": chroms,
            "start": starts,
            "end": ends,
            "id": [f"{c}:{s}-{e}" for c, s, e in zip(chroms, starts, ends, strict=False)],
            "left_pad": left_pads,
            "right_pad": right_pads,
        }
    )
    outp = tables_dir / f"{name}_coords.parquet"
    coords.to_parquet(outp, index=False)
    logger.info(f"[{name}] wrote {outp}")


def build_from_cfg(cfg: dict):
    out_root = Path(cfg["out_zarr"])
    root = zarr.open_group(str(out_root), mode="a")
    L = int(cfg["sequence_length"])
    T = int(cfg["target_bins"])
    B = int(cfg.get("batch_size", 64))
    agg = str(cfg.get("agg", "mean"))  # mean|sum|median
    store_seq_onehot = bool(cfg.get("store_seq_onehot", False))

    tables_dir = out_root.parent / "tables"

    for sp, spec in cfg["species"].items():
        write_species(
            root=root,
            name=sp,
            fasta_path=spec["fasta"],
            bed_path=spec["bed"],
            bigwigs=spec["bigwigs"],
            L=L,
            T=T,
            B=B,
            tables_dir=tables_dir,
            agg=agg,
            store_seq_onehot=store_seq_onehot,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    import yaml

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    build_from_cfg(cfg)
    print("done.")


if __name__ == "__main__":
    main()
