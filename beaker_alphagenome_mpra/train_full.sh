#!/usr/bin/env bash
# Full lentiMPRA HepG2 finetune of the AlphaGenome encoder via the sequence path.
# Usage: train_full.sh <probing|finetune>
#   probing  -> freeze encoder, train head only  (paper "AG MPRA (Probing)")
#   finetune -> train encoder + head end-to-end   (paper "AG MPRA (Fine-tuned)")
set -euo pipefail

REGIME="${1:-}"
case "${REGIME}" in
  probing)  FREEZE=true;  BS=256 ;;
  finetune) FREEZE=false; BS=64  ;;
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

# W&B: use the key's default entity (override the repo's team entity) + a clear project.
uv run --frozen python regrex/mpra_train.py \
  data=mpra model=mpra_alphagenome \
  data.csv_path=/output/HepG2_split.csv \
  data.sequence_col=seq "data.target_cols=[mean_value]" data.split_col=split \
  data.batch_size=${BS} data.num_workers=8 \
  model.freeze_backbone=${FREEZE} \
  name=ag-mpra-hepg2-${REGIME} \
  logger.project=alphagenome-mpra-regrex logger.entity=null \
  matmul_precision.precision=medium \
  learning_rate=3e-4 trainer.max_epochs=100 \
  hydra.run.dir=/output/${REGIME}
