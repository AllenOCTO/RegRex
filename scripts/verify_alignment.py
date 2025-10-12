#!/usr/bin/env python3
"""
Visual verification of aligned sequences from HAL file.
This script extracts sequences for a triplet and analyzes actual alignment quality.
"""

import argparse
import subprocess

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, show_stats=False, level="DEBUG")


def extract_maf_alignment(hal_file, ref_genome, ref_chrom, ref_start, ref_end, target_genomes):
    """Extract MAF alignment block for a specific region."""
    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        "/data/:/data",
        "--entrypoint",
        "bash",
        "quay.io/comparative-genomics-toolkit/cactus:v3.0.0-gpu",
        "-c",
        f"hal2maf {hal_file} stdout "
        f"--refGenome {ref_genome} "
        f"--refSequence {ref_chrom} "
        f"--start {ref_start} "
        f"--length {ref_end - ref_start} "
        f"--targetGenomes {','.join(target_genomes)} "
        f"--noDupes",
    ]

    logger.debug(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(f"hal2maf failed with return code {result.returncode}")
        logger.error(f"stderr: {result.stderr}")
        raise RuntimeError(f"Failed to extract MAF: {result.stderr}")

    logger.debug(f"hal2maf succeeded, output length: {len(result.stdout)} characters")
    return result.stdout


def parse_maf_block(maf_content):
    """Parse MAF format and extract aligned sequences with gaps.

    Note: MAF blocks are separate alignments. Each block has all species
    with the same length (padded with gaps). We need to handle blocks properly.
    """
    blocks = []
    current_block = {}

    lines = maf_content.strip().split("\n")
    logger.debug(f"Parsing MAF with {len(lines)} lines")

    for line_num, line in enumerate(lines):
        line = line.strip()

        # Empty line or 'a' line starts a new block
        if not line or line.startswith("#"):
            continue

        if line.startswith("a"):
            # Save previous block if it exists
            if current_block:
                blocks.append(current_block)
            current_block = {}
            continue

        if line.startswith("s"):
            # s line format: s species.chrom start length strand total_length sequence
            parts = line.split()

            if len(parts) < 7:
                logger.warning(f"Skipping malformed MAF line {line_num}: {line[:100]}")
                continue

            if parts[0] != "s":
                continue

            species_chrom = parts[1]
            species = species_chrom.split(".")[0]
            sequence = parts[6]

            current_block[species] = sequence

    # Don't forget the last block
    if current_block:
        blocks.append(current_block)

    logger.info(f"Parsed {len(blocks)} alignment blocks")

    # Now we need to stitch blocks together properly
    # Each block should have the same species, but may have gaps where species don't align
    all_species = set()
    for block in blocks:
        all_species.update(block.keys())

    logger.debug(f"Found species across all blocks: {all_species}")

    # Create a combined alignment by concatenating blocks
    # For each block, if a species is missing, add gaps of the same length as others
    result = {sp: [] for sp in all_species}

    for block_num, block in enumerate(blocks):
        # Get the length of this block (should be same for all species in the block)
        block_length = len(next(iter(block.values()))) if block else 0

        for species in all_species:
            if species in block:
                result[species].append(block[species])
            else:
                # Species not in this block - add gaps
                result[species].append("-" * block_length)

    # Concatenate all blocks for each species
    final_result = {}
    for species in all_species:
        final_result[species] = "".join(result[species])
        logger.info(f"Final {species}: {len(final_result[species])} bp total")

    return final_result


def analyze_maf_alignment(sequences, species_names):
    """Analyze alignment quality from MAF sequences (which include gaps)."""
    if not sequences:
        logger.error("No sequences provided for analysis")
        return None

    # Get sequence lengths (should all be the same in MAF)
    lengths = {sp: len(seq) for sp, seq in sequences.items()}
    logger.debug(f"Sequence lengths: {lengths}")

    if len(set(lengths.values())) > 1:
        logger.warning(f"Sequences have different lengths: {lengths}")
        return None

    alignment_length = list(lengths.values())[0]
    logger.info(f"Alignment length: {alignment_length} bp")

    # Count different types of positions
    stats = {"alignment_length": alignment_length, "species": {}}

    for species in species_names:
        if species not in sequences:
            logger.warning(f"{species} not found in alignment")
            stats["species"][species] = {"coverage": 0, "coverage_pct": 0.0}
            continue

        seq = sequences[species]
        non_gap = sum(1 for c in seq if c != "-")
        stats["species"][species] = {
            "coverage": non_gap,
            "coverage_pct": 100 * non_gap / alignment_length if alignment_length > 0 else 0,
        }
        logger.debug(
            f"{species} coverage: {non_gap}/{alignment_length} ({stats['species'][species]['coverage_pct']:.1f}%)"
        )

    # Calculate pairwise identities (excluding gap positions)
    sp_list = list(species_names)
    stats["pairwise"] = {}

    for i, sp1 in enumerate(sp_list):
        for sp2 in sp_list[i + 1 :]:
            if sp1 not in sequences or sp2 not in sequences:
                continue

            seq1 = sequences[sp1]
            seq2 = sequences[sp2]

            identical = 0
            comparable = 0

            for c1, c2 in zip(seq1, seq2, strict=False):
                if c1 != "-" and c2 != "-":
                    comparable += 1
                    if c1.upper() == c2.upper():
                        identical += 1

            identity_pct = 100 * identical / comparable if comparable > 0 else 0
            stats["pairwise"][f"{sp1}-{sp2}"] = {
                "identical": identical,
                "comparable": comparable,
                "identity_pct": identity_pct,
            }
            logger.debug(f"{sp1}-{sp2}: {identical}/{comparable} ({identity_pct:.1f}%)")

    # Three-way identity (all three aligned and identical)
    if len(sp_list) == 3 and all(sp in sequences for sp in sp_list):
        seq1, seq2, seq3 = [sequences[sp] for sp in sp_list]

        identical_all = 0
        comparable_all = 0

        for c1, c2, c3 in zip(seq1, seq2, seq3, strict=False):
            if c1 != "-" and c2 != "-" and c3 != "-":
                comparable_all += 1
                if c1.upper() == c2.upper() == c3.upper():
                    identical_all += 1

        stats["three_way"] = {
            "identical": identical_all,
            "comparable": comparable_all,
            "identity_pct": 100 * identical_all / comparable_all if comparable_all > 0 else 0,
        }
        logger.debug(f"Three-way: {identical_all}/{comparable_all} ({stats['three_way']['identity_pct']:.1f}%)")

    return stats


def display_alignment_sample(sequences, species_map, window_width=80, sample_positions=None):
    """Display a sample of the alignment."""
    if not sequences:
        return "No alignment data available"

    output = []
    alignment_length = len(list(sequences.values())[0])

    if sample_positions is None:
        # Sample from beginning, middle, and end
        sample_positions = [
            (0, min(200, alignment_length)),
            (alignment_length // 2 - 100, alignment_length // 2 + 100),
            (max(0, alignment_length - 200), alignment_length),
        ]

    for start, end in sample_positions:
        if start >= alignment_length:
            continue
        end = min(end, alignment_length)

        output.append(f"\n{'=' * 100}")
        output.append(f"Alignment sample: positions {start}-{end}")
        output.append("=" * 100)

        for i in range(start, end, window_width):
            chunk_end = min(i + window_width, end)
            output.append(f"\nPosition {i}-{chunk_end}:")

            seqs_chunk = {}
            for species, seq in sequences.items():
                display_name = species_map.get(species, species)
                chunk = seq[i:chunk_end]
                output.append(f"{display_name:20s} {chunk}")
                seqs_chunk[species] = chunk

            # Add conservation line
            if len(sequences) == 3:
                sp_list = list(sequences.keys())
                seq_list = [seqs_chunk[sp] for sp in sp_list]

                conservation = ""
                for chars in zip(*seq_list, strict=False):
                    non_gap = [c for c in chars if c != "-"]
                    if len(non_gap) == 0:
                        conservation += " "
                    elif len(non_gap) == 1:
                        conservation += "."
                    elif all(c.upper() == non_gap[0].upper() for c in non_gap):
                        conservation += "*"
                    elif len(set(c.upper() for c in non_gap)) == 2:
                        conservation += ":"
                    else:
                        conservation += " "

                output.append(f"{'Conservation:':20s} {conservation}")

    return "\n".join(output)


def verify_triplet_from_bed(triplet_file, triplet_index, hal_file):
    """
    Verify a triplet from the tri_mapped output file.

    Args:
        triplet_file: Path to the triplet summary file (e.g., conserved_windows_threshold30.csv)
        triplet_index: Index of triplet to check (0-based)
        hal_file: Path to the HAL file
    """
    # Read the triplet file
    with open(triplet_file) as f:
        header = f.readline().strip().split(",")
        for i, line in enumerate(f):
            if i == triplet_index:
                fields = line.strip().split(",")
                break
        else:
            raise ValueError(f"Triplet index {triplet_index} not found")

    # Parse the triplet information
    data = dict(zip(header, fields, strict=False))

    logger.info(f"Extracting triplet {triplet_index}:")
    logger.info(f"  {data}")

    # Extract sequences
    species_map = {"Homo_sapiens": "Human", "Macaca_mulatta": "Macaque", "Callithrix_jacchus": "Marmoset"}

    # Parse coordinates using rsplit
    regions = {}
    for species in ["Homo_sapiens", "Macaca_mulatta", "Callithrix_jacchus"]:
        window = data[f"{species}_window"]
        chrom, start, end = window.rsplit("_", 2)
        start = int(start)
        end = int(end)
        regions[species] = (chrom, start, end)
        logger.info(f"  {species}: {chrom}:{start}-{end} ({end - start:,} bp)")

    # Extract MAF alignment using human as reference
    logger.info("Extracting alignment from HAL file...")
    ref_species = "Homo_sapiens"
    ref_chrom, ref_start, ref_end = regions[ref_species]
    target_species = ["Macaca_mulatta", "Callithrix_jacchus"]

    maf_content = extract_maf_alignment(hal_file, ref_species, ref_chrom, ref_start, ref_end, target_species)

    logger.debug(f"MAF content length: {len(maf_content)} characters")
    logger.debug(f"First 500 chars of MAF:\n{maf_content[:500]}")

    # Parse MAF to get aligned sequences
    sequences = parse_maf_block(maf_content)

    if not sequences:
        logger.error("No sequences found in MAF alignment")
        return

    logger.info(f"Found sequences for: {list(sequences.keys())}")

    # Analyze alignment
    species_names = ["Homo_sapiens", "Macaca_mulatta", "Callithrix_jacchus"]
    stats = analyze_maf_alignment(sequences, species_names)

    if stats is None:
        logger.error("Could not analyze alignment")
        return

    # Display results
    print("\n" + "=" * 100)
    print("ALIGNMENT ANALYSIS RESULTS")
    print("=" * 100)
    print(f"\nAlignment length: {stats['alignment_length']:,} bp")

    print("\nCoverage (non-gap bases):")
    for species in species_names:
        if species in stats["species"]:
            sp_stats = stats["species"][species]
            display_name = species_map.get(species, species)
            print(f"  {display_name:15s}: {sp_stats['coverage']:,} bp ({sp_stats['coverage_pct']:.1f}%)")

    print("\nPairwise alignment identity (of aligned positions):")
    for pair, pair_stats in stats["pairwise"].items():
        sp1, sp2 = pair.split("-")
        name1 = species_map.get(sp1, sp1)
        name2 = species_map.get(sp2, sp2)
        print(
            f"  {name1}-{name2:12s}: {pair_stats['identical']:,} / {pair_stats['comparable']:,} aligned positions ({pair_stats['identity_pct']:.1f}%)"
        )

    if "three_way" in stats:
        tw = stats["three_way"]
        print("\nThree-way identity (all three species aligned and identical):")
        print(f"  {tw['identical']:,} / {tw['comparable']:,} positions ({tw['identity_pct']:.1f}%)")

    # Display sample alignment
    print(display_alignment_sample(sequences, species_map))

    print("\n" + "=" * 100)
    print("INTERPRETATION:")
    print("=" * 100)
    print("- Coverage shows what % of the alignment has actual sequence (vs gaps)")
    print("- Pairwise identity is calculated only on positions where both species have sequence")
    print("- For conserved regions, expect 70-95% identity between human-macaque")
    print("- For conserved regions, expect 60-85% identity between human-marmoset")
    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(description="Visually verify aligned sequences from triplet data")
    parser.add_argument("--triplet-file", required=True, help="Path to triplet summary file")
    parser.add_argument("--index", type=int, default=0, help="Index of triplet to check (default: 0)")
    parser.add_argument(
        "--hal-file", default="/data/datasets/sequence_models/hal/hg38_rheMac10_calJac4.hal", help="Path to HAL file"
    )

    args = parser.parse_args()

    verify_triplet_from_bed(args.triplet_file, args.index, args.hal_file)


if __name__ == "__main__":
    main()
