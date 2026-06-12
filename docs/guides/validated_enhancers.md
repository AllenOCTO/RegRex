# Validated enhancer evaluation

This mode scores models on user-supplied validated natural enhancers with an explicit, user-managed label-to-track map.

- User-driven mapping only.
- Accuracy-first metrics.
- No taxonomy canonicalization, parent fallback, or modality filtering.

## Workflow

1. Generate a mapping stub (optionally supply FASTA files to derive sequences):

```bash
# Stub only (no FASTA required)
uv run python -m enhancerdesigner.evaluation.prepare_validated_enhancer_eval \
  --csv data/enhancers/motor_cortex_enhancers.csv \
  --target-column "Primary TCP" \
  --species-filter hg38

# Derive sequences and write extended table
uv run python -m enhancerdesigner.evaluation.prepare_validated_enhancer_eval \
  --csv data/enhancers/motor_cortex_enhancers.csv \
  --target-column "Primary TCP" \
  --fasta hg38=/path/to/hg38.fa \
  --fasta mm10=/path/to/mm10.fa
```

1. Fill `target_to_track` with real model track names in `conf/eval/validated_enhancers_motor_cortex.yaml`.
1. Run evaluation:

```bash
uv run python enhancerdesigner/evaluate.py eval=validated_enhancers_motor_cortex
```

## Outputs

- `validated_enhancers__per_row.parquet` — one row per enhancer with target label/track, target rank, and specificity values.
- `validated_enhancers__skipped.parquet` — rows dropped due to missing sequence or null mapping.
- `validated_enhancers__summary.parquet` — long-form summary metrics.
