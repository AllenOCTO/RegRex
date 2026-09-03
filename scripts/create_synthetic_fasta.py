#!/usr/bin/env python3
"""
Generate a synthetic FASTA file with random DNA sequence for toy dataset builds.

Outputs:
  <output>.fa          — FASTA with one entry per chromosome
  <output>.fa.fai      — samtools-compatible index (required by pyfaidx / zarr build)
  <output>.chrom.sizes — two-column chromosome-sizes file (chrom, size)
"""

import argparse

import numpy as np

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

# ── Defaults — adjust here or via CLI args ─────────────────────────────────
# Three chromosomes map to train / val / test chromosome-based splits.
DEFAULT_CHROM_SIZES: dict[str, int] = {
    "chrA": 500_000,
    "chrB": 500_000,
    "chrC": 500_000,
}
DEFAULT_SEED: int = 42
DEFAULT_LINE_WIDTH: int = 60  # bases per FASTA line; samtools convention is 60


def write_fasta(
    output_fa: str,
    chrom_sizes: dict[str, int],
    seed: int = DEFAULT_SEED,
    line_width: int = DEFAULT_LINE_WIDTH,
) -> None:
    """
    Write a synthetic FASTA file, its .fai index, and a .chrom.sizes file.

    Args:
        output_fa:   Path to the output .fa file.  The .fai and .chrom.sizes
                     files are written to the same directory with derived names.
        chrom_sizes: Ordered dict mapping chromosome name → length in bases.
        seed:        RNG seed; same seed always produces identical sequences.
        line_width:  Bases written per FASTA line.  Must match the .fai
                     ``bases_per_line`` field; do not change after building a zarr.
    """
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    fai_rows: list[tuple[str, int, int, int, int]] = []

    logger.info(f"Writing FASTA → {output_fa}")
    with open(output_fa, "wb") as fa:
        for chrom, size in chrom_sizes.items():
            header = f">{chrom}\n".encode("ascii")
            fa.write(header)
            seq_offset = fa.tell()  # byte offset of first base — written to .fai

            seq = "".join(rng.choice(bases, size=size))
            for i in range(0, size, line_width):
                fa.write(seq[i : i + line_width].encode("ascii") + b"\n")

            fai_rows.append((chrom, size, seq_offset, line_width, line_width + 1))
            logger.info(f"  {chrom}: {size:,} bp")

    fai_path = output_fa + ".fai"
    logger.info(f"Writing index → {fai_path}")
    with open(fai_path, "w") as fai:
        for chrom, size, offset, bpl, bytpl in fai_rows:
            fai.write(f"{chrom}\t{size}\t{offset}\t{bpl}\t{bytpl}\n")

    sizes_path = output_fa.removesuffix(".fa") + ".chrom.sizes"
    logger.info(f"Writing chrom sizes → {sizes_path}")
    with open(sizes_path, "w") as sz:
        for chrom, size in chrom_sizes.items():
            sz.write(f"{chrom}\t{size}\n")

    logger.info("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic FASTA + .fai + .chrom.sizes for toy dataset builds.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default three-chromosome layout (3 × 500 kbp, seed 42)
  %(prog)s --output genome/toy_genome.fa

  # Custom chromosomes
  %(prog)s --output genome/toy_genome.fa \\
           --chroms chrA:200000,chrB:200000,chrC:200000 \\
           --seed 7
        """,
    )
    parser.add_argument("--output", required=True, help="Output .fa path")
    parser.add_argument(
        "--chroms",
        default=None,
        help=(
            "Comma-separated chrom:size pairs, e.g. chrA:500000,chrB:500000,chrC:500000. "
            f"Default: {','.join(f'{c}:{s}' for c, s in DEFAULT_CHROM_SIZES.items())}"
        ),
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"RNG seed (default: {DEFAULT_SEED})")
    parser.add_argument(
        "--line-width",
        type=int,
        default=DEFAULT_LINE_WIDTH,
        help=f"Bases per FASTA line (default: {DEFAULT_LINE_WIDTH})",
    )
    args = parser.parse_args()

    if args.chroms:
        chrom_sizes: dict[str, int] = {}
        for pair in args.chroms.split(","):
            name, size_str = pair.strip().split(":")
            chrom_sizes[name.strip()] = int(size_str.strip())
    else:
        chrom_sizes = DEFAULT_CHROM_SIZES

    write_fasta(args.output, chrom_sizes, seed=args.seed, line_width=args.line_width)


if __name__ == "__main__":
    main()
