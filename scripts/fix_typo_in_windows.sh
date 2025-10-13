#!/bin/bash
log_message() {
	local message="$1"
	local timestamp=$(date +"%Y-%m-%d %H:%M:%S")
	echo "[${timestamp}] ${message}"
}
log_message "Creating genomic windows for species: Homo_sapiens, Macaca_mulatta, Callithrix_jacchus"

for species in Homo_sapiens Macaca_mulatta Callithrix_jacchus; do
	docker run -v /data/:/data quay.io/comparative-genomics-toolkit/cactus:v3.0.0-gpu \
		halStats --chromSizes ${species} \
		/data/datasets/sequence_models/hal/hg38_rheMac10_calJac4.hal \
		>/data/datasets/sequence_models/genomes/windows/196kb/${species}.genome

	docker run -v /data/:/data quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
		bedtools makewindows \
		-g /data/datasets/sequence_models/genomes/windows/196kb/${species}.genome \
		-w 196608 |
		awk '{print $0"\t"$1"_"$2"_"$3}' \
			>/data/datasets/sequence_models/genomes/windows/196kb/${species}_196kb_windows.bed
done

# Run liftover for all combinations
log_message "Running liftover for all combinations"
parallel -j 6 --bar --halt now,fail=1 --colsep ' ' '
  docker run --rm -v /data/:/data \
    --entrypoint bash quay.io/comparative-genomics-toolkit/cactus:v3.0.0-gpu \
    -c "halLiftover \
         /data/datasets/sequence_models/hal/hg38_rheMac10_calJac4.hal \
         {1} \
         /data/datasets/sequence_models/genomes/windows/196kb/{1}_196kb_windows.bed \
         {2} \
         /data/datasets/sequence_models/overlaps/hg38_rheMac10_calJac4/overlap_regions/{1}_to_{2}.bed \
         --noDupes"
' :::: /data/datasets/sequence_models/overlaps/hg38_rheMac10_calJac4/combinations.txt

log_message "Intersect liftover results with target windows to get paired files"
parallel -j 6 --bar --halt now,fail=1 --colsep ' ' '
  docker run --rm -v /data/:/data \
    --entrypoint bash quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
    -c "bedtools intersect \
         -a /data/datasets/sequence_models/overlaps/hg38_rheMac10_calJac4/overlap_regions/{1}_to_{2}.bed \
         -b /data/datasets/sequence_models/genomes/windows/196kb/{2}_196kb_windows.bed \
         -wa -wb \
         > /data/datasets/sequence_models/overlaps/hg38_rheMac10_calJac4/paired/{1}_to_{2}_paired.bed"
' :::: /data/datasets/sequence_models/overlaps/hg38_rheMac10_calJac4/combinations.txt

log_message "Process paired files to filter and format"

find /data/datasets/sequence_models/overlaps/hg38_rheMac10_calJac4/paired/ -name "*_paired.bed" |
	parallel -j 8 --bar --halt now,fail=1 \
		uv run python scripts/process_paired_overlaps.py \
		-i {} \
		--keep-best-only \
		--min-interval-size 50 \
		-o /data/datasets/sequence_models/overlaps/hg38_rheMac10_calJac4/filtered/ \
		-w 196608 \
		-p 30.0

# Find conserved windows across all three species
log_message "Finding conserved windows across all three species"
uv run python scripts/find_conserved_windows.py \
	--data-dir /data/datasets/sequence_models/overlaps/hg38_rheMac10_calJac4/filtered \
	--species Homo_sapiens Macaca_mulatta Callithrix_jacchus \
	--threshold 30 \
	--output-dir /data/datasets/sequence_models/overlaps/hg38_rheMac10_calJac4/tri_mapped \
	--save-log \
	--save-orthology-graph

# Generate Zarr configuration files
log_message "Generating Zarr configuration files"
uv run python scripts/generate_zarr_config.py

# Run Zarr build
log_message "Running Zarr build"
uv run python -m enhancerdesigner.data.zarr_build preprocess=toy_build

# Create Zarr dataset
log_message "Creating Zarr dataset"
uv run python scripts/build_orthology_index.py \
	--zarr-root /scratch/basal_ganglia_dataset.zarr \
	--orthology-graph /data/datasets/sequence_models/overlaps/hg38_rheMac10_calJac4/tri_mapped/orthology_graph.pkl \
	--species Homo_sapiens Macaca_mulatta \
	--output-dir /scratch/basal_ganglia_index \
	--split-ratios 0.8 0.1 0.1 \
	--seed 42
