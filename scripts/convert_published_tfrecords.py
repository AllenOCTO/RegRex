"""Reproduce the Enformer / Borzoi training zarr datasets from their published TFRecords.

Self-contained entry point for :func:`regrex.data.tfr_to_zarr.convert_species` that records the
exact parameters used to build the canonical GCS datasets, so the conversion is reproducible and
documented in one place (rather than in ad-hoc run scripts).

Datasets:
  * ``enformer`` (Basenji2 "barnyard", ``basenji_barnyard``): human 5313 / mouse 1643 tracks,
    196,608 bp input (re-extracted from FASTA; records store 131,072 bp one-hot), 896x128 bp bins,
    official train/valid/test splits.
  * ``borzoi`` (``borzoi-paper``): human 7611 / mouse 2608 stranded tracks, 524,288 bp input
    (integer sequence read directly), 6144x32 bp bins, 8-fold CV. The stored ``split`` uses the
    released-replicate assignment test=fold3 / val=fold4; the ground-truth ``fold`` column lets
    ``regrex.data.tfr_to_zarr.assign_splits_from_folds`` re-derive any other replicate's split
    without re-converting.

Sequences are FASTA-verified against the records on a sampled subset during the run
(``verify_every``). Fidelity of a finished dataset can be checked with
``scripts/validate_tfr_zarr.py``.

Example (default: rebuild both, human+mouse, straight to the canonical GCS paths):
    uv run python scripts/convert_published_tfrecords.py

    # just Borzoi human, to a local dir, 64 workers, first 5000 records (smoke):
    uv run python scripts/convert_published_tfrecords.py --dataset borzoi --species human \
        --out-root /scratch/tmp/zarr --n-workers 64 --limit 5000

Requires the ``tf`` and (for ``gs://`` I/O) ``gcs`` dependency groups:
    uv sync --group tf --group gcs
"""

import argparse
import os

# CPU conversion; keep the GPU free and avoid a TF/GPU context in worker processes.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from regrex.data.tfr_to_zarr import convert_species
from regrex.utils.logger import setup_logger

logger = setup_logger("convert_published_tfrecords")

# Per-dataset build parameters. `species` entries are (group_name, source_subdir, genome_index,
# fasta_filename); Basenji shards embed a genome index (human=0/mouse=1), Borzoi does not (None).
DATASETS = {
    "enformer": {
        "source": "enformer",
        "src_subdir": "basenji_barnyard/data",
        "out_name": "enformer_barnyard",
        "input_length": 196608,
        "bin_size": 128,
        "chunk_size": 8,
        "chunk_tracks": None,
        "n_workers": 1,  # one-hot re-extraction is light; sequential + buffered chunk writes
        "fold_split": None,
        "species": [("human", "human", 0, "hg38.fa"), ("mouse", "mouse", 1, "mouse.fa")],
    },
    "borzoi": {
        "source": "borzoi",
        "src_subdir": "borzoi-paper/data",
        "out_name": "borzoi_paper",
        "input_length": 524288,
        "bin_size": 32,
        "chunk_size": 1,  # 93 MB/record targets: one chunk per record (also best for training)
        "chunk_tracks": 100000,  # clamped to num_targets -> all tracks in one chunk
        "n_workers": 48,  # CPU-bound (de)compression; parallelize across shards
        "fold_split": {"val_folds": [4], "test_folds": [3]},  # released-replicate CV assignment
        "species": [("human", "hg38", None, "hg38.fa"), ("mouse", "mm10", None, "mouse.fa")],
    },
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["enformer", "borzoi", "both"], default="both")
    p.add_argument("--species", choices=["human", "mouse", "both"], default="both")
    p.add_argument("--src-root", default="/scratch/kasia", help="parent of basenji_barnyard/ and borzoi-paper/")
    p.add_argument(
        "--out-root", default="gs://s2f-data/datasets/multi-species", help="parent of the output .zarr stores"
    )
    p.add_argument("--fasta-dir", default="/scratch/kasia/genomes/fasta", help="local genome FASTAs (pyfaidx)")
    p.add_argument("--n-workers", type=int, default=None, help="override the per-dataset worker count")
    p.add_argument("--verify-every", type=int, default=2000, help="sampled FASTA sequence check (0 disables)")
    p.add_argument("--target-dtype", default="float16")
    p.add_argument("--limit", type=int, default=None, help="convert only the first N records (testing)")
    args = p.parse_args()

    datasets = ["enformer", "borzoi"] if args.dataset == "both" else [args.dataset]
    for name in datasets:
        spec = DATASETS[name]
        out_zarr = f"{args.out_root.rstrip('/')}/{spec['out_name']}/dataset.zarr"
        n_workers = args.n_workers if args.n_workers is not None else spec["n_workers"]
        species = spec["species"] if args.species == "both" else [s for s in spec["species"] if s[0] == args.species]

        for group_name, src_subdir, genome_index, fasta_file in species:
            species_dir = f"{args.src_root.rstrip('/')}/{spec['src_subdir']}/{src_subdir}"
            logger.info(f"=== {name}:{group_name} -> {out_zarr} ({n_workers} workers) ===")
            summary = convert_species(
                species_dir,
                group_name,
                genome_index=genome_index,
                out_zarr=out_zarr,
                source=spec["source"],
                input_length=spec["input_length"],
                bin_size=spec["bin_size"],
                fasta_path=f"{args.fasta_dir.rstrip('/')}/{fasta_file}",
                target_dtype=args.target_dtype,
                chunk_size=spec["chunk_size"],
                chunk_tracks=spec["chunk_tracks"],
                n_workers=n_workers,
                verify_every=args.verify_every,
                limit=args.limit,
                **(spec["fold_split"] or {}),
            )
            logger.info(f"=== {name}:{group_name} done: {summary} ===")
    logger.info("all requested conversions done")


if __name__ == "__main__":
    main()
