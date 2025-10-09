# enhancerdesigner/data/zarr_build.py
import numpy as np
import pandas as pd
import pyBigWig
import zarr
from numcodecs import Blosc, VLenUTF8
from pyfaidx import Fasta

NUC2IDX = str.maketrans("ACGTNacgtn", "0123401234")


def seq_to_indices(seq: str) -> np.ndarray:
    return np.frombuffer(seq.translate(NUC2IDX).encode(), dtype=np.uint8) - ord("0")


def recenter(chrom, start, end, L):
    mid = (start + end) // 2
    s = max(0, mid - L // 2)
    return chrom, s, s + L


def bigwig_bins(bw, chrom, start, end, T):
    vals = bw.stats(chrom, start, end, nBins=T, type="mean")
    arr = np.array([0.0 if v is None else v for v in vals], dtype=np.float32)
    mask = np.array([0.0 if v is None else 1.0 for v in vals], dtype=np.float32)
    return arr, mask


def write_species(root, name, fasta, bed, bigwigs, L, T, B):
    windows = pd.read_csv(bed, sep="\t", header=None, names=["chrom", "start", "end"])
    rec = [recenter(c, int(s), int(e), L) for c, s, e in windows.itertuples(index=False)]
    chroms = [r[0] for r in rec]
    starts = np.array([r[1] for r in rec], dtype=np.int64)
    ends = np.array([r[2] for r in rec], dtype=np.int64)
    N, F = len(rec), len(bigwigs)

    g = root.require_group(name)
    comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
    seq_arr = g.require_dataset("seq", shape=(N, L), chunks=(B, L), dtype="uint8", compressor=comp, overwrite=True)
    tgt_arr = g.require_dataset(
        "target", shape=(N, T, F), chunks=(B, T, min(512, F)), dtype="float32", compressor=comp, overwrite=True
    )
    msk_arr = g.require_dataset(
        "mask", shape=(N, T, F), chunks=(B, T, min(512, F)), dtype="float32", compressor=comp, overwrite=True
    )
    ids_arr = g.require_dataset("ids", shape=(N,), chunks=(B,), dtype=object, object_codec=VLenUTF8(), overwrite=True)
    coords = g.require_group("coords")
    chr_arr = coords.require_dataset(
        "chrom", shape=(N,), chunks=(B,), dtype=object, object_codec=VLenUTF8(), overwrite=True
    )
    st_arr = coords.require_dataset("start", shape=(N,), chunks=(B,), dtype="int64", overwrite=True)
    en_arr = coords.require_dataset("end", shape=(N,), chunks=(B,), dtype="int64", overwrite=True)

    fa = Fasta(fasta)
    bws = {k: pyBigWig.open(v) for k, v in bigwigs.items()}
    try:
        for i in range(0, N, B):
            j = min(i + B, N)
            b = j - i
            # sequences
            seq_batch = np.zeros((b, L), dtype=np.uint8)
            for k in range(b):
                c, s, e = chroms[i + k], int(starts[i + k]), int(ends[i + k])
                seq = fa[c][s:e].seq
                if len(seq) < L:
                    seq = seq + "N" * (L - len(seq))
                elif len(seq) > L:
                    seq = seq[:L]
                seq_batch[k] = seq_to_indices(seq)
            # targets, masks
            tgt_batch = np.zeros((b, T, F), dtype=np.float32)
            msk_batch = np.ones((b, T, F), dtype=np.float32)
            for f_idx, (_, bw) in enumerate(bws.items()):
                for k in range(b):
                    c, s, e = chroms[i + k], int(starts[i + k]), int(ends[i + k])
                    vals, msk = bigwig_bins(bw, c, s, e, T)
                    tgt_batch[k, :, f_idx] = vals
                    msk_batch[k, :, f_idx] = msk
            # write
            seq_arr[i:j] = seq_batch
            tgt_arr[i:j] = tgt_batch
            msk_arr[i:j] = msk_batch
            ids = [f"{chroms[i + k]}:{starts[i + k]}-{ends[i + k]}" for k in range(b)]
            ids_arr[i:j] = ids
            chr_arr[i:j] = chroms[i:j]
            st_arr[i:j] = starts[i:j]
            en_arr[i:j] = ends[i:j]
    finally:
        for bw in bws.values():
            bw.close()
        fa.close()


def build_from_cfg(cfg: dict):
    root = zarr.open_group(cfg["out_zarr"], mode="a")
    L, T, B = cfg["sequence_length"], cfg["target_bins"], cfg.get("batch_size", 64)
    for sp, spec in cfg["species"].items():
        write_species(root, sp, spec["fasta"], spec["bed"], spec["bigwigs"], L, T, B)


# simple CLI
def main():
    import argparse

    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    build_from_cfg(cfg)
    print("done.")


if __name__ == "__main__":
    main()
