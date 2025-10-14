import pandas as pd

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, level="DEBUG")

# Load the FASTA index
fasta_fai_df = pd.read_csv(
    "/data/datasets/sequence_models/genomes/fasta/calJac4.fa.fai",
    sep="\t",
    header=None,
    names=["chrom", "size", "offset", "linebases", "linewidth"],
)

# Load the chromosome alias file from UCSC
# This file has columns: ucsc, assembly, genbank, refseq
df = pd.read_csv(
    "/data/datasets/sequence_models/genomes/fasta/calJac4.chromAlias.txt",
    sep="\t",
    comment="#",
    header=None,
    names=["ucsc", "assembly", "genbank", "refseq"],
)

logger.info(f"Loaded chromAlias file with {len(df)} entries")
logger.debug(f"Columns in chromAlias: {df.columns.tolist()}")
logger.debug(f"First few rows:\n{df.head()}")

# The FASTA uses UCSC-style names (chrN), so we use the 'ucsc' column
# The HAL likely uses RefSeq names, so we map refseq -> ucsc
df_clean = df[["refseq", "ucsc"]].copy()

# Remove any rows where refseq or ucsc is NaN
df_clean = df_clean.dropna()

# Rename for consistency with rest of code
df_clean.columns = ["refseq", "chrom"]

logger.info(f"After cleaning, have {len(df_clean)} refseq->ucsc mappings")

# Check overlaps between FASTA chromosomes and UCSC names
fasta_chroms = set(fasta_fai_df["chrom"])
alias_chroms = set(df_clean["chrom"])

overlap = fasta_chroms & alias_chroms
only_in_fasta = fasta_chroms - alias_chroms
only_in_alias = alias_chroms - fasta_chroms

logger.info(f"Chromosomes in both FASTA and alias file: {len(overlap)}")
logger.info(f"Chromosomes only in FASTA: {len(only_in_fasta)}")
logger.info(f"Chromosomes only in alias file: {len(only_in_alias)}")

if len(only_in_fasta) > 0:
    logger.warning(f"Sample of chromosomes only in FASTA ({len(only_in_fasta)} total), showing first 15:")
    for chrom in sorted(only_in_fasta)[:15]:
        logger.warning(f"  - {chrom}")

if len(only_in_alias) > 0:
    logger.warning(f"Sample of chromosomes only in alias ({len(only_in_alias)} total), showing first 15:")
    for chrom in sorted(only_in_alias)[:15]:
        logger.warning(f"  - {chrom}")

# Create the mapping table: refseq -> chrom (for use in HAL -> FASTA translation)
# This maps from HAL names (refseq) to FASTA names (ucsc/chrom)
mapping_df = df_clean.copy()

# Sort by refseq for easier reading
mapping_df = mapping_df.sort_values("refseq").reset_index(drop=True)

logger.info(f"Created mapping table with {len(mapping_df)} entries")
logger.debug("First 10 mappings:")
logger.debug(f"\n{mapping_df.head(10)}")

logger.debug("Last 10 mappings:")
logger.debug(f"\n{mapping_df.tail(10)}")

# Save the mapping file
output_path = "/data/datasets/sequence_models/genomes/calJac4_hal_to_fasta_mapping.tsv"
mapping_df.to_csv(output_path, sep="\t", index=False, header=False)
logger.info(f"Saved mapping to: {output_path}")
