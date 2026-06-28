#!/usr/bin/env bash
# test_skip_pretrained_download.sh
#
# Validates that resuming a finetuning run skips the pretrained-weight download
# for all three supported model types: Enformer, Borzoi, and AlphaGenome.
#
# Each model is trained for 2 epochs (first run), then the same command is
# re-issued with max_epochs=4 (second run).  The second run must auto-resume
# from the first-run checkpoint and log the skip-download message instead of
# downloading weights from HuggingFace.
#
# Usage:
#   bash scripts/test_skip_pretrained_download.sh
#
# Requirements:
#   - /data/aland/L1_and_L2_5.zarr          (Enformer)
#   - /data/aland/tables                     (Enformer coordinate tables)
#   - /data/aland/L1_and_L2_5_borzoi.zarr   (Borzoi)
#   - /data/aland/borzoi_tables             (Borzoi coordinate tables)
#   - /data/aland/L1_and_L2_5_alphagenome.zarr  (AlphaGenome)
#   - /data/aland/alphagenome_tables        (AlphaGenome coordinate tables)

set -euo pipefail

# ── Run names ────────────────────────────────────────────────────────────────
ENFORMER_NAME=test_skip_dl_enformer
BORZOI_NAME=test_skip_dl_borzoi
ALPHAGENOME_NAME=test_skip_dl_alphagenome

# ── Clean up any previous test runs so the first call always starts fresh ────
echo "Removing previous test run dirs (if any)..."
rm -rf \
    "hydraruns/${ENFORMER_NAME}" \
    "hydraruns/${BORZOI_NAME}" \
    "hydraruns/${ALPHAGENOME_NAME}"

# ── Shared Hydra/trainer overrides ───────────────────────────────────────────
COMMON="trainer.val_check_interval=50 +trainer.limit_train_batches=100"

# ── Helpers ──────────────────────────────────────────────────────────────────
LOG_DIR="$(mktemp -d)"
PASS=0
FAIL=0

check_resume() {
    local label="$1"
    local log_file="$2"
    local ok=true

    if ! grep -q "Skipping pretrained weight download" "$log_file"; then
        echo "  MISSING: 'Skipping pretrained weight download'"
        ok=false
    fi
    if ! grep -q "Restored all states from the checkpoint" "$log_file"; then
        echo "  MISSING: 'Restored all states from the checkpoint'"
        ok=false
    fi

    if $ok; then
        echo "PASS: $label"
        PASS=$((PASS + 1))
    else
        echo "FAIL: $label"
        FAIL=$((FAIL + 1))
    fi
}

# ── Enformer ─────────────────────────────────────────────────────────────────
echo ""
echo "=== Enformer: run 1 (2 epochs, fresh start) ==="
uv run python enhancerdesigner/train.py \
    --config-name config_finetune \
    data.zarr_root=/data/aland/L1_and_L2_5.zarr \
    trainer.max_epochs=2 \
    $COMMON \
    name=$ENFORMER_NAME

echo ""
echo "=== Enformer: run 2 (resume to 4 epochs — must skip download) ==="
uv run python enhancerdesigner/train.py \
    --config-name config_finetune \
    data.zarr_root=/data/aland/L1_and_L2_5.zarr \
    trainer.max_epochs=4 \
    $COMMON \
    name=$ENFORMER_NAME \
    2>&1 | tee "$LOG_DIR/enformer_resume.log"
check_resume "Enformer" "$LOG_DIR/enformer_resume.log"

# ── Borzoi ────────────────────────────────────────────────────────────────────
echo ""
echo "=== Borzoi: run 1 (2 epochs, fresh start) ==="
uv run python enhancerdesigner/train.py \
    --config-name config_finetune_borzoi \
    data.zarr_root=/data/aland/L1_and_L2_5_borzoi.zarr \
    data.split_config.tables_dir=/data/aland/borzoi_tables \
    trainer.max_epochs=2 \
    $COMMON \
    name=$BORZOI_NAME

echo ""
echo "=== Borzoi: run 2 (resume to 4 epochs — must skip download) ==="
uv run python enhancerdesigner/train.py \
    --config-name config_finetune_borzoi \
    data.zarr_root=/data/aland/L1_and_L2_5_borzoi.zarr \
    data.split_config.tables_dir=/data/aland/borzoi_tables \
    trainer.max_epochs=4 \
    $COMMON \
    name=$BORZOI_NAME \
    2>&1 | tee "$LOG_DIR/borzoi_resume.log"
check_resume "Borzoi" "$LOG_DIR/borzoi_resume.log"

# ── AlphaGenome ───────────────────────────────────────────────────────────────
echo ""
echo "=== AlphaGenome: run 1 (2 epochs, fresh start) ==="
uv run python enhancerdesigner/train.py \
    --config-name config_finetune_alphagenome \
    data.zarr_root=/data/aland/L1_and_L2_5_alphagenome.zarr \
    data.split_config.tables_dir=/data/aland/alphagenome_tables \
    data.batch_size=1 \
    trainer.max_epochs=2 \
    $COMMON \
    name=$ALPHAGENOME_NAME

echo ""
echo "=== AlphaGenome: run 2 (resume to 4 epochs — must skip download) ==="
uv run python enhancerdesigner/train.py \
    --config-name config_finetune_alphagenome \
    data.zarr_root=/data/aland/L1_and_L2_5_alphagenome.zarr \
    data.split_config.tables_dir=/data/aland/alphagenome_tables \
    data.batch_size=1 \
    trainer.max_epochs=4 \
    $COMMON \
    name=$ALPHAGENOME_NAME \
    2>&1 | tee "$LOG_DIR/alphagenome_resume.log"
check_resume "AlphaGenome" "$LOG_DIR/alphagenome_resume.log"

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "────────────────────────────────────────"
echo "Results: ${PASS}/3 passed, ${FAIL}/3 failed"
echo "Logs: $LOG_DIR"
echo "────────────────────────────────────────"
[ "$FAIL" -eq 0 ]
