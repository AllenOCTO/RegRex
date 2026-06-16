# Validated enhancer evaluation

!!! tip "TL;DR"

    ```bash
    # 1. Generate target-to-track mapping stub
    uv run python -m enhancerdesigner.evaluation.prepare_validated_enhancer_eval \
      --csv data/enhancers/motor_cortex_enhancers.csv \
      --target-column "Primary TCP" \
      --species-filter hg38

    # 2. Find real track names for your model
    python -c "from enhancerdesigner.models import load_model; print(load_model('BG-human-dilatedCNN').target_names)"

    # 3. Fill target_to_track in conf/eval/validated_enhancers_motor_cortex.yaml
    # 4. Run evaluation
    uv run python enhancerdesigner/evaluate.py eval=validated_enhancers_motor_cortex
    ```

This mode scores models on user-supplied validated natural enhancers with an explicit, user-managed label-to-track map.

- User-driven mapping only.
- Accuracy-first metrics.
- No taxonomy canonicalization, parent fallback, or modality filtering.

## Workflow

### 1. Generate a mapping stub

Optionally supply FASTA files to derive sequences:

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

### 2. Find real track names for your model

```python
from enhancerdesigner.models import load_model
load_model("BG-human-dilatedCNN").target_names  # list, or {species: list}
```

### 3. Fill the manifest

Every label in `target_column` **must** be a key in `target_to_track`.
Each value may be one of:

- A single track name string (`L5_ET: L5_ET_Adamts2`).
- A list of track names when one label collapses across multiple model tracks
  (`Pvalb: [Pvalb_Calb1, Pvalb_Other]`).
- `null` or an empty list to skip rows with that label.

Every non-skip track must exist in `model.target_names`.

```yaml
# conf/eval/validated_enhancers_motor_cortex.yaml
manifest:
  entries:
    - entry_type: validated_enhancer_eval
      model: BG-human-dilatedCNN
      enhancer_table: data/enhancers/motor_cortex_enhancers.csv
      sequence_column: enhancer_sequence
      enhancer_id_column: Enhancer ID
      target_column: Primary TCP
      species_filter: [hg38]   # optional
      target_to_track:
        L5_ET: L5_ET_Adamts2
        Pvalb: [Pvalb_Calb1, Pvalb_Other]   # multiple tracks per label
        Vip:   null            # skip
      metrics:
        - validated_enhancer_top1_accuracy
        - validated_enhancer_topk_accuracy
        - validated_enhancer_target_rank
        - validated_enhancer_specificity_ratio
```

With multi-track targets, metrics use the following semantics:

- **top-1 / top-k**: a row counts as correct if **any** of its target tracks is
  the argmax / appears in top-k.
- **target_rank**: the **best** (lowest-rank) target track is used.
- **specificity_ratio**: `max(target track scores) / mean(non-target scores)`.

### 4. Run

```bash
uv run python enhancerdesigner/evaluate.py eval=validated_enhancers_motor_cortex
```

## Outputs

Results are written to `output_dir` in **both** parquet and CSV formats:

- `validated_enhancers__per_row.{parquet,csv}` — per-enhancer scores, ranks, predicted top-1 track.
- `validated_enhancers__summary.{parquet,csv}` — top-1 / top-k / rank / specificity metrics.
- `validated_enhancers__skipped.{parquet,csv}` — rows dropped (`missing_sequence` or `unmapped_target`).

In the CSV outputs, list-valued columns (e.g. `target_tracks`) are joined with `;`.

## Strict contract

Errors fire **before** inference:

- Every label in `target_column` **must** be a key in `target_to_track`.
- Every non-skip track value **must** exist in `model.target_names`.
- `null` or `[]` = skip those rows; missing sequence = skipped automatically.
