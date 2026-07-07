#!/usr/bin/env bash
# Full lentiMPRA HepG2 finetune of the AlphaGenome encoder via the sequence path.
# Usage: train_full.sh <probing|finetune>
#   probing  -> freeze encoder, train head only  (paper "AG MPRA (Probing)")
#   finetune -> train encoder + head end-to-end   (paper "AG MPRA (Fine-tuned)")
set -euo pipefail

REGIME="${1:-}"
case "${REGIME}" in
  # probing  = Stage 1 only (encoder frozen, head trained).
  probing)  REGIME_OVERRIDES=(two_stage.enabled=false model.freeze_backbone=true) ;;
  # finetune = two-stage (probe frozen head -> unfreeze encoder), per the config default.
  finetune) REGIME_OVERRIDES=(two_stage.enabled=true) ;;
  *) echo "usage: $0 <probing|finetune>" >&2; exit 1 ;;
esac

export HYDRA_FULL_ERROR=1
export HYDRA_OUTPUT_DIR=/output

CODE_SRC=/code
WORKDIR=/tmp/regrex_mpra
rm -rf "${WORKDIR}"; mkdir -p "${WORKDIR}"
cp -a "${CODE_SRC}/." "${WORKDIR}/"; chmod -R u+w "${WORKDIR}"; cd "${WORKDIR}"

# Reproducible env from the lockfile.
if ! command -v uv >/dev/null 2>&1; then
  python -m pip install --upgrade pip >/dev/null; python -m pip install uv
fi
export UV_PROJECT_ENVIRONMENT="${WORKDIR}/.venv"
rm -rf "${WORKDIR}/.venv"
uv sync --frozen

# Full HepG2 split (fold 10 -> test, 1 -> val, else train); comma-separated.
# Rebuild the lentiMPRA construct fed to AlphaGenome: CRE + minimal promoter + barcode
# = 281 bp (matches the standalone alphagenome_FT_MPRA LentiMPRADataset; -> 3 encoder bins).
uv run --frozen python - <<'PY'
import pandas as pd
PROMOTER = "TCCATTATATACCCTCTAGTGTCGGTTCACGCAATG"  # 36 bp minimal promoter
BARCODE = "AGAGACTGAGGCCAC"                        # 15 bp barcode
df = pd.read_csv("/data/HepG2.tsv", sep="\t")
df["seq"] = df["seq"] + PROMOTER + BARCODE          # 230 -> 281 bp
df["split"] = "train"
df.loc[df["fold"] == 1, "split"] = "val"
df.loc[df["fold"] == 10, "split"] = "test"
df.to_csv("/output/HepG2_split.csv", index=False)
print("rows:", len(df), "| seq_len:", int(df["seq"].str.len().iloc[0]), "| splits:", df["split"].value_counts().to_dict())
PY

# Full recipe lives in config_finetune_alphagenome_mpra_seq (Adam wd 1e-6, no scheduler,
# flatten+MLP head, revcomp+random_shift aug, effective batch 1024, two-stage). The launcher
# only supplies the data path, run naming/output, W&B target, and the per-regime toggle.
uv run --frozen python regrex/mpra_train.py \
  --config-name config_finetune_alphagenome_mpra_seq \
  data.csv_path=/output/HepG2_split.csv \
  name=ag-mpra-hepg2-${REGIME} \
  logger.project=alphagenome-mpra-regrex logger.entity=null \
  hydra.run.dir=/output/${REGIME} \
  "${REGIME_OVERRIDES[@]}"
