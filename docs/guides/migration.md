# Migration guide

## Variant effect prediction

For a multi-track model, set `variant_effects.target_idx` explicitly when running
the variant effects CLI. Earlier versions selected all tracks when this option
was omitted. Pass a track name, index, or list of the tracks you want to score.
A single-track model still selects its only track automatically.

VCF and TSV loaders now keep the first accepted occurrence of each normalized
allele. A TSV row with an explicit REF that disagrees with the FASTA is skipped.
Check the genome build and correct the source row before scoring it. GWAS rows
without a declared REF still use the FASTA reference. In both formats,
`max_variants` limits accepted unique alleles. Existing runs with duplicates,
mismatches or early skipped records can therefore return different rows.

In CLI exports, the `index` column in `targets.txt` identifies the model track in
the selected species head. Use row order to match tracks to prediction columns.
Set `variant_effects.reference_assembly` if your workflow needs the FASTA assembly
in the `genome` column; runs that omit the assembly now leave that field blank.
