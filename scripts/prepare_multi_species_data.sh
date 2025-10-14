#!/bin/bash
set -euo pipefail

#===============================================================================
# Multi-Species Genome Alignment Pipeline
#
# Prepares genomic windows and cross-species alignments for multi-species
# model training. Takes a YAML config and runs through 5 stages:
#   1. Create genomic windows from HAL
#   2. Cross-species liftover (halLiftover)
#   3. Intersect with target windows (bedtools)
#   4. Process and filter overlaps
#   5. Build orthology graph
#
# Each stage is checkpointed - rerun to resume from failures.
#
# Usage:
#   bash scripts/prepare_multi_species_data.sh <config.yaml>
#
# Example:
#   bash scripts/prepare_multi_species_data.sh conf/pipeline/3species_nonoverlap.yaml
#===============================================================================

# Get absolute paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Check arguments
if [ $# -ne 1 ]; then
	echo "ERROR: Config file required"
	echo "Usage: bash $0 <config.yaml>"
	exit 1
fi

CONFIG_FILE="$1"
if [ ! -f "$CONFIG_FILE" ]; then
	echo "ERROR: Config file not found: $CONFIG_FILE"
	exit 1
fi

echo "================================================================================"
echo "MULTI-SPECIES ALIGNMENT PIPELINE"
echo "================================================================================"
echo "Config:  $CONFIG_FILE"
echo "Started: $(date)"
echo ""

# Parse YAML using Python (more reliable than yq)
parse_yaml() {
	local config_file="$1"
	local key_path="$2"

	uv run python - <<EOF
import sys
import yaml

try:
    with open("${config_file}") as f:
        config = yaml.safe_load(f)
    
    # Navigate nested keys (e.g., "hal.file" -> config['hal']['file'])
    keys = "${key_path}".split('.')
    value = config
    for key in keys:
        value = value[key]
    
    # Handle lists
    if isinstance(value, list):
        print(' '.join(str(v) for v in value))
    else:
        print(value)
except KeyError as e:
    print(f"ERROR: Key not found in config: ${key_path}", file=sys.stderr)
    sys.exit(1)
except Exception as e:
    print(f"ERROR: Failed to parse config: {e}", file=sys.stderr)
    sys.exit(1)
EOF
}

# Read configuration
HAL_FILE=$(parse_yaml "$CONFIG_FILE" "hal.file")
SPECIES_LIST=$(parse_yaml "$CONFIG_FILE" "species")
WINDOW_SIZE=$(parse_yaml "$CONFIG_FILE" "windows.size")
WINDOW_STEP=$(parse_yaml "$CONFIG_FILE" "windows.step")
MIN_INTERVAL=$(parse_yaml "$CONFIG_FILE" "alignment.min_interval_size")
THRESHOLD=$(parse_yaml "$CONFIG_FILE" "alignment.threshold_percent")
OUTPUT_BASE=$(parse_yaml "$CONFIG_FILE" "output.base_dir")
N_JOBS=$(parse_yaml "$CONFIG_FILE" "parallel.jobs")

# Validate HAL file exists
if [ ! -f "$HAL_FILE" ]; then
	echo "ERROR: HAL file not found: $HAL_FILE"
	exit 1
fi

# Create output directories
WINDOWS_DIR="${OUTPUT_BASE}/windows"
OVERLAPS_DIR="${OUTPUT_BASE}/overlaps"
FILTERED_DIR="${OUTPUT_BASE}/filtered"
RESULTS_DIR="${OUTPUT_BASE}/results"

mkdir -p "$WINDOWS_DIR" "${OVERLAPS_DIR}/overlap_regions" "${OVERLAPS_DIR}/paired" \
	"$FILTERED_DIR" "$RESULTS_DIR"

# Convert species list to array
IFS=' ' read -ra SPECIES_ARRAY <<<"$SPECIES_LIST"

# Log configuration
echo "Configuration:"
echo "  HAL file:       ${HAL_FILE}"
echo "  Species:        ${SPECIES_LIST}"
echo "  Window size:    ${WINDOW_SIZE} bp"
echo "  Window step:    ${WINDOW_STEP} bp"
echo "  Min interval:   ${MIN_INTERVAL} bp"
echo "  Threshold:      ${THRESHOLD}%"
echo "  Output:         $OUTPUT_BASE"
echo "  Parallel jobs:  $N_JOBS"
echo ""

#===============================================================================
# STAGE 1: Create Genomic Windows
#===============================================================================

STAGE_DONE="${OUTPUT_BASE}/.stage1_windows.done"

if [ -f "$STAGE_DONE" ]; then
	echo "[SKIP] Stage 1: Windows already created"
	echo ""
else
	echo "================================================================================"
	echo "STAGE 1: Creating genomic windows"
	echo "================================================================================"

	for species in "${SPECIES_ARRAY[@]}"; do
		echo "[$species] Extracting chromosome sizes from HAL..."

		GENOME_FILE="${WINDOWS_DIR}/${species}.genome"
		WINDOWS_FILE="${WINDOWS_DIR}/${species}_${WINDOW_SIZE}bp_windows.bed"

		# Extract chromosome sizes
		docker run --rm -v /data/:/data --entrypoint bash \
			quay.io/comparative-genomics-toolkit/cactus:v3.0.0-gpu \
			-c "halStats --chromSizes ${species} ${HAL_FILE}" \
			>"$GENOME_FILE"

		# Create windows
		echo "[$species] Creating windows (size=${WINDOW_SIZE}, step=${WINDOW_STEP})..."
		docker run --rm -v /data/:/data \
			quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
			bedtools makewindows \
			-g "$GENOME_FILE" \
			-w "$WINDOW_SIZE" \
			-s "$WINDOW_STEP" |
			awk '{print $0"\t"$1"_"$2"_"$3}' \
				>"$WINDOWS_FILE"

		NUM_WINDOWS=$(wc -l <"$WINDOWS_FILE")
		echo "[$species] Created ${NUM_WINDOWS} windows"
		echo ""
	done

	touch "$STAGE_DONE"
fi

#===============================================================================
# STAGE 2: Cross-Species Liftover
#===============================================================================

STAGE_DONE="${OUTPUT_BASE}/.stage2_liftover.done"

if [ -f "$STAGE_DONE" ]; then
	echo "[SKIP] Stage 2: Liftover already completed"
	echo ""
else
	echo "================================================================================"
	echo "STAGE 2: Cross-species liftover"
	echo "================================================================================"

	# Generate all species pairs (excluding self-comparisons)
	COMBINATIONS_FILE="${OVERLAPS_DIR}/combinations.txt"
	>"$COMBINATIONS_FILE"

	for species1 in "${SPECIES_ARRAY[@]}"; do
		for species2 in "${SPECIES_ARRAY[@]}"; do
			if [ "$species1" != "$species2" ]; then
				echo "$species1 $species2" >>"$COMBINATIONS_FILE"
			fi
		done
	done

	NUM_PAIRS=$(wc -l <"$COMBINATIONS_FILE")
	echo "Running halLiftover for ${NUM_PAIRS} species pairs..."
	echo "(This may take several hours depending on genome sizes)"
	echo ""

	# Run liftover in parallel
	parallel -j "$N_JOBS" --bar --halt now,fail=1 --colsep ' ' \
		'docker run --rm -v /data/:/data \
            --entrypoint bash quay.io/comparative-genomics-toolkit/cactus:v3.0.0-gpu \
            -c "halLiftover \
                 '"$HAL_FILE"' \
                 {1} \
                 '"$WINDOWS_DIR"'/{1}_'"$WINDOW_SIZE"'bp_windows.bed \
                 {2} \
                 '"$OVERLAPS_DIR"'/overlap_regions/{1}_to_{2}.bed \
                 --noDupes"' \
		:::: "$COMBINATIONS_FILE"

	echo ""
	touch "$STAGE_DONE"
fi

#===============================================================================
# STAGE 3: Intersect with Target Windows
#===============================================================================

STAGE_DONE="${OUTPUT_BASE}/.stage3_intersect.done"

if [ -f "$STAGE_DONE" ]; then
	echo "[SKIP] Stage 3: Intersection already completed"
	echo ""
else
	echo "================================================================================"
	echo "STAGE 3: Intersecting lifted regions with target windows"
	echo "================================================================================"

	COMBINATIONS_FILE="${OVERLAPS_DIR}/combinations.txt"
	NUM_PAIRS=$(wc -l <"$COMBINATIONS_FILE")

	echo "Processing ${NUM_PAIRS} species pairs..."
	echo ""

	parallel -j "$N_JOBS" --bar --halt now,fail=1 --colsep ' ' \
		'docker run --rm -v /data/:/data \
            --entrypoint bash quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
            -c "bedtools intersect \
                 -a '"$OVERLAPS_DIR"'/overlap_regions/{1}_to_{2}.bed \
                 -b '"$WINDOWS_DIR"'/{2}_'"$WINDOW_SIZE"'bp_windows.bed \
                 -wa -wb \
                 > '"$OVERLAPS_DIR"'/paired/{1}_to_{2}_paired.bed"' \
		:::: "$COMBINATIONS_FILE"

	echo ""
	touch "$STAGE_DONE"
fi

#===============================================================================
# STAGE 4: Process Paired Overlaps
#===============================================================================

STAGE_DONE="${OUTPUT_BASE}/.stage4_process.done"

if [ -f "$STAGE_DONE" ]; then
	echo "[SKIP] Stage 4: Overlap processing already completed"
	echo ""
else
	echo "================================================================================"
	echo "STAGE 4: Processing paired overlaps"
	echo "================================================================================"
	echo "Calculating aligned base pairs and filtering..."
	echo ""

	cd "$PROJECT_ROOT"

	# Process all paired files
	find "${OVERLAPS_DIR}/paired/" -name "*_paired.bed" |
		parallel -j "$N_JOBS" --bar --halt now,fail=1 \
			uv run python scripts/process_paired_overlaps.py \
			-i {} \
			--keep-best-only \
			--min-interval-size "$MIN_INTERVAL" \
			-o "$FILTERED_DIR" \
			-w "$WINDOW_SIZE" \
			-p "$THRESHOLD" \
			--no-log-file

	echo ""
	touch "$STAGE_DONE"
fi

#===============================================================================
# STAGE 5: Build Orthology Graph
#===============================================================================

STAGE_DONE="${OUTPUT_BASE}/.stage5_orthology.done"

if [ -f "$STAGE_DONE" ]; then
	echo "[SKIP] Stage 5: Orthology graph already built"
	echo ""
else
	echo "================================================================================"
	echo "STAGE 5: Building orthology graph"
	echo "================================================================================"
	echo "Finding conserved windows across species..."
	echo ""

	cd "$PROJECT_ROOT"

	uv run python scripts/find_conserved_windows.py \
		--data-dir "$FILTERED_DIR" \
		--species $SPECIES_LIST \
		--threshold "$THRESHOLD" \
		--output-dir "$RESULTS_DIR" \
		--save-log \
		--save-orthology-graph

	echo ""
	touch "$STAGE_DONE"
fi

#===============================================================================
# PIPELINE COMPLETE
#===============================================================================

echo "================================================================================"
echo "PIPELINE COMPLETE"
echo "================================================================================"
echo "Finished: $(date)"
echo ""
echo "Output locations:"
echo "  Windows:          ${WINDOWS_DIR}"
echo "  Liftover:         ${OVERLAPS_DIR}/overlap_regions"
echo "  Paired:           ${OVERLAPS_DIR}/paired"
echo "  Filtered:         ${FILTERED_DIR}"
echo "  Results:          ${RESULTS_DIR}"
echo ""
echo "Key outputs:"
echo "  Orthology graph:  ${RESULTS_DIR}/orthology_graph.pkl"
echo "  Triplets CSV:     ${RESULTS_DIR}/conserved_triplets.csv"
echo ""
echo "Next steps:"
echo ""
echo "  1. Verify alignment (optional):"
echo "     uv run python scripts/verify_alignment.py \\"
echo "       --triplet-file ${RESULTS_DIR}/conserved_triplets.csv \\"
echo "       --hal-file ${HAL_FILE} \\"
echo "       --index 0"
echo ""
echo "  2. Generate zarr config:"
echo "     uv run python scripts/generate_zarr_config.py"
echo ""
echo "  3. Build zarr dataset:"
echo "     uv run python -m enhancerdesigner.data.zarr_build preprocess=full_build"
echo ""
echo "  4. Build orthology index:"
echo "     uv run python scripts/build_orthology_index.py \\"
echo "       --zarr-root /scratch1/basal_ganglia/dataset.zarr \\"
echo "       --orthology-graph ${RESULTS_DIR}/orthology_graph.pkl \\"
echo "       --species ${SPECIES_LIST} \\"
echo "       --output-dir /scratch1/basal_ganglia/index"
echo ""
