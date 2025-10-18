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

# Load the HAL chromosomes with sizes
hal_genome_df = pd.read_csv(
    "/data/datasets/sequence_models/genomes/windows/196kb/Callithrix_jacchus.genome",
    sep="\t",
    header=None,
    names=["chrom", "size"],
)

# Load Nelson's mapping file
df = pd.read_csv(
    "/data/datasets/sequence_models/genomes/fasta/calJac4_chromAlias.tsv",
    sep="\t",
)

# Create UCSC names
df["ucsc"] = "chr" + df["name"]
df.loc[df["name"].str.startswith("Un"), "ucsc"] += df["refseq"].str.replace(r"\.(\d+)$", r"v\1", regex=True)

# Create mapping: refseq (HAL names) -> ucsc (FASTA names)
mapping_df = df[["refseq", "ucsc"]].dropna().copy()
mapping_df.columns = ["refseq", "chrom"]

logger.info(f"Loaded {len(hal_genome_df)} HAL chromosomes")
logger.info(f"Loaded {len(fasta_fai_df)} FASTA chromosomes")
logger.info(f"Created mapping with {len(mapping_df)} entries")

# Create sets for mapping
fasta_chroms = set(fasta_fai_df["chrom"])
hal_to_fasta = {}

for _, row in mapping_df.iterrows():
    refseq_name = row["refseq"]
    ucsc_name = row["chrom"]
    if ucsc_name in fasta_chroms:
        hal_to_fasta[refseq_name] = ucsc_name

# Find mappable and unmappable HAL chromosomes
mappable = []
unmappable = []

for _, row in hal_genome_df.iterrows():
    hal_chrom = row["chrom"]
    hal_size = row["size"]

    if hal_chrom in hal_to_fasta:
        mappable.append({"hal_chrom": hal_chrom, "fasta_chrom": hal_to_fasta[hal_chrom], "size": hal_size})
    else:
        unmappable.append({"hal_chrom": hal_chrom, "size": hal_size})

mappable_df = pd.DataFrame(mappable)
unmappable_df = pd.DataFrame(unmappable)

# Report results
logger.info("\n=== Mapping Results ===")
logger.info(f"Mappable HAL chromosomes: {len(mappable_df)} / {len(hal_genome_df)}")
logger.info(f"Coverage: {len(mappable_df) / len(hal_genome_df) * 100:.1f}%")

if len(unmappable_df) > 0:
    total_unmappable_size = unmappable_df["size"].sum()
    logger.warning(f"\nUnmappable HAL chromosomes: {len(unmappable_df)}")
    logger.warning(f"Total size of unmappable chromosomes: {total_unmappable_size:,} bp")

    # Sort by size descending and show top N
    unmappable_sorted = unmappable_df.sort_values("size", ascending=False)
    N_TOP = 10
    logger.warning(f"\nTop {N_TOP} largest unmappable chromosomes:")
    for _, row in unmappable_sorted.head(N_TOP).iterrows():
        logger.warning(f"  {row['hal_chrom']}: {row['size']:,} bp")

    # Save all unmappable chromosomes to file
    unmappable_output = "/data/datasets/sequence_models/genomes/calJac4_unmappable_hal_chroms.tsv"
    unmappable_sorted.to_csv(unmappable_output, sep="\t", index=False)
    logger.info(f"Saved {len(unmappable_sorted)} unmappable chromosomes to: {unmappable_output}")

# Save the mapping file (refseq -> chrom format for easy lookup)
output_path = "/data/datasets/sequence_models/genomes/calJac4_hal_to_fasta_mapping.tsv"
mapping_df.sort_values("refseq").to_csv(output_path, sep="\t", index=False, header=False)
logger.info(f"\nSaved mapping to: {output_path}")
