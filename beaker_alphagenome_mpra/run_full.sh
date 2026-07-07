#!/bin/bash
# Submit the full RegRex AlphaGenome MPRA runs (HepG2 probing + fine-tuned) to Beaker.
# Usage: ./run_full.sh [--dry-run]
# Overrides: BUDGET, CLUSTER, IMAGE, GPU_COUNT, WORKSPACE, DATA_DATASET, REPO_PATH
set -euo pipefail

BUDGET="${BUDGET:-ai1/octo.ai}"
CLUSTER="${CLUSTER:-ai1/octo.ai-aws-g6e}"
IMAGE="${IMAGE:-ai1-fab/cuda12.8-ubuntu22.04-notorch}"
GPU_COUNT="${GPU_COUNT:-1}"
WORKSPACE="${WORKSPACE:-ai1/tony-internship2}"
DATA_DATASET="${DATA_DATASET:-01KWW60B3PVHDR48QQME6EMBBZ}"
DRY_RUN="false"
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN="true"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="${REPO_PATH:-$(cd "${SCRIPT_DIR}/.." && pwd)}"  # repo root (dir above this script)
TEMPLATE="${SCRIPT_DIR}/experiment_full.yaml"
SPEC="${SCRIPT_DIR}/.experiment_full.rendered.yaml"
CODE_DIR="${REPO_PATH}"

command -v beaker >/dev/null || { echo "[ERROR] beaker CLI not found." >&2; exit 1; }
[[ -f "${TEMPLATE}" ]] || { echo "[ERROR] ${TEMPLATE} not found." >&2; exit 1; }
[[ -d "${CODE_DIR}" ]] || { echo "[ERROR] Repo path ${CODE_DIR} not found." >&2; exit 1; }

# WANDB secret: pull key from env or RegRex/.env, write it into the workspace.
if [[ -z "${WANDB_API_KEY:-}" && -f "$HOME/github/RegRex/.env" ]]; then
  WANDB_API_KEY=$(grep -E '^WANDB_API_KEY=' "$HOME/github/RegRex/.env" | head -1 | sed 's/^WANDB_API_KEY=//') || true
fi
WANDB_SECRET=""
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  echo "[INFO] Writing WANDB secret to ${WORKSPACE}..."
  printf "%s" "${WANDB_API_KEY}" | beaker secret write --workspace "${WORKSPACE}" wandb_api_key \
    || { echo "[ERROR] Failed to write WANDB secret." >&2; exit 1; }
  WANDB_SECRET="wandb_api_key"
else
  echo "[ERROR] No WANDB_API_KEY (env or RegRex/.env); W&B logging would fail." >&2; exit 1
fi

DS_NAME="regrex-ag-mpra-code-$(date +%Y%m%d-%H%M%S)"
if [[ "${DRY_RUN}" == "true" ]]; then
  CODE_DATASET="<dataset-created-on-submit>"
  echo "[INFO] --dry-run: skipping dataset upload."
else
  STAGE_DIR="$(mktemp -d)"; trap 'rm -rf "${STAGE_DIR}"' EXIT
  echo "[INFO] Staging ${CODE_DIR}..."
  rsync -a \
    --exclude '.venv/' --exclude '.git' --exclude '.git/' \
    --exclude '**/__pycache__/' --exclude '*.egg-info/' \
    --exclude 'build/' --exclude 'dist/' --exclude 'htmlcov/' \
    --exclude 'hydraruns/' --exclude '.pytest_cache/' \
    --exclude '.experiment*.rendered.yaml' \
    "${CODE_DIR}/" "${STAGE_DIR}/"
  echo "[INFO] Uploading staged code as dataset '${DS_NAME}'..."
  upload_out=$(beaker dataset create --name "${DS_NAME}" --workspace "${WORKSPACE}" \
    --desc "RegRex mpra-branch worktree (AlphaGenome MPRA full runs)" "${STAGE_DIR}" 2>&1)
  CODE_DATASET=$(echo "${upload_out}" | grep -oE '[0-9A-Z]{26}' | head -n1)
  [[ -n "${CODE_DATASET}" ]] || { echo "${upload_out}" >&2; echo "[ERROR] Could not parse dataset ID." >&2; exit 1; }
  echo "[INFO] Code dataset: ${CODE_DATASET}"
fi

sed \
  -e "s|__BUDGET__|${BUDGET}|g" \
  -e "s|__CLUSTER__|${CLUSTER}|g" \
  -e "s|__IMAGE__|${IMAGE}|g" \
  -e "s|__GPU_COUNT__|${GPU_COUNT}|g" \
  -e "s|__CODE_DATASET__|${CODE_DATASET}|g" \
  -e "s|__DATA_DATASET__|${DATA_DATASET}|g" \
  -e "s|__WANDB_SECRET__|${WANDB_SECRET}|g" \
  "${TEMPLATE}" > "${SPEC}"
echo "[INFO] Rendered spec -> ${SPEC}"

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "[INFO] --dry-run: rendered spec below, not submitting."; cat "${SPEC}"; exit 0
fi

echo "[INFO] Submitting experiment to ${WORKSPACE}..."
out=$(beaker experiment create --workspace "${WORKSPACE}" "${SPEC}" 2>&1) || { echo "${out}" >&2; echo "[ERROR] Submission failed." >&2; exit 1; }
echo "${out}"
exp_id=$(echo "${out}" | sed -nE 's/^Experiment ([[:alnum:]]+) submitted.*/\1/p')
[[ -n "${exp_id}" ]] && echo "[INFO] Experiment: ${exp_id}"
