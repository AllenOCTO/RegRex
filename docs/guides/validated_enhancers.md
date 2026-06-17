# Validated enhancer evaluation

!!! tip "TL;DR"

    ```bash
    # 1. Scaffold a manifest comparing one or more models on a validated-enhancer
    #    table. Repeat --model per checkpoint; they fan out across every entry.
    #    restrict_to_shared_targets is written by default, so models with
    #    different cell-type subsets are compared fairly (shared intersection),
    #    and class_column/positive_class_prefixes are auto-seeded for AUROC.
    uv run python -m enhancerdesigner.evaluation.prepare_manifest \
      --model /data/zoo/V1_human_DCNN_2048.ckpt \
      --model /data/zoo/V1_macaque_DCNN_2048.ckpt \
      --model /data/zoo/V1_mouse_DCNN_2048.ckpt \
      --validated csv=data/enhancers/motor_cortex_enhancers.csv target_column="Primary TCP" \
          fasta=hg38=/path/to/hg38.fa fasta=mm10=/path/to/mm10.fa \
      --output-yaml conf/eval/motor_cortex.manifest.yaml

    # 2. Find the model's track names to fill target_to_track. For a local .ckpt
    #    use the architecture loader (load_model() resolves registry/HF names only):
    uv run python -c "from enhancerdesigner.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint as L; print(L('/data/zoo/V1_human_DCNN_2048.ckpt', map_location='cpu').target_names)"

    # 3. Edit conf/eval/motor_cortex.manifest.yaml: replace each `null` in
    #    target_to_track with the matching track name (or a list, or leave null to skip).
    # 4. Run evaluation.
    uv run python enhancerdesigner/evaluate.py eval=motor_cortex.manifest output_dir=eval_output
    ```

    Single model? Pass one `--model`. Models with **different track names**
    (not just different subsets)? Use `--model-group a,b --model-group c,d` so each
    group gets its own mapping. See [Comparing multiple models](#comparing-multiple-models-on-the-same-table).

This mode scores models on user-supplied validated natural enhancers with an explicit, user-managed label-to-track map.

- User-driven mapping only.
- Accuracy-first metrics.
- No taxonomy canonicalization, parent fallback, or modality filtering.
- Sequences are fetched at evaluation time from genome FASTA(s) using the
  `coord_column` of the table, or read directly from a pre-extracted
  `sequence_column` when set.

## Input table

The eval expects a CSV (or parquet) with at least an ID, target label, and a
sequence source (coordinates + assembly, or a pre-extracted sequence column).
A `class_column` is optional and enables AUROC.

Example — first rows of [data/enhancers/motor_cortex_enhancers.csv](../../data/enhancers/motor_cortex_enhancers.csv)
(978 rows total: 741 mm10 + 237 hg38):

| Enhancer ID | Species | Coordinates                | Primary TCP | Class              |
| ----------- | ------- | -------------------------- | ----------- | ------------------ |
| AiE2004m    | mm10    | chr15:60705812-60706366    | L5_ET       | On_Target_strong   |
| AiE2010m    | mm10    | chr3:14829295-14829893     | L6_IT_Car3  | On_Target_strong   |
| AiE2013m    | mm10    | chr12:9487855-9488437      | L6_IT       | On_Target_strong   |
| AiE2016m    | mm10    | chr1:193298203-193298703   | Vip         | On_Target_weak     |
| hDLX        | hg38    | chr7:97011967-97012494     | GABAergic   | _NaN_              |

Column roles in the manifest:

- `enhancer_id_column` (`Enhancer ID`) — unique identifier for each row.
- `target_column` (`Primary TCP`) — the cell-type label keyed in `target_to_track`.
- `coord_column` (`Coordinates`) — `chr:start-end` for FASTA fetching.
- `species_column` (`Species`) — assembly key into the `fasta` mapping. Only
  required when more than one assembly is declared.
- `class_column` (`Class`, optional) — experimental hit class. Rows whose
  value starts with any prefix in `positive_class_prefixes` count as
  positives for AUROC; the rest count as negatives. Rows with a missing class
  are reported as `drop_reason="missing_class"`. `prepare_manifest` seeds
  `class_column: Class` + `positive_class_prefixes: [On_Target]` automatically
  when the table has a `Class` column, so the per-row `is_positive` flag and
  AUROC are computed by default (edit or delete them in the YAML to change).

## Workflow

### 1. Generate a manifest template

The prepare command writes a manifest YAML to
`conf/eval/<csv_stem>.manifest.yaml` (override with `--output-yaml`). It does
not modify the input CSV or write any derived sequence table.

You must supply either `--fasta` (one per assembly) or `--sequence-column`:

```bash
# Fetch sequences from FASTA at evaluation time (recommended)
uv run python -m enhancerdesigner.evaluation.prepare_manifest \
  --csv data/enhancers/motor_cortex_enhancers.csv \
  --target-column "Primary TCP" \
  --fasta hg38=/path/to/hg38.fa \
  --fasta mm10=/path/to/mm10.fa

# Or: read sequences directly from a column in the CSV
uv run python -m enhancerdesigner.evaluation.prepare_manifest \
  --csv data/enhancers/my_enhancers.csv \
  --target-column "Primary TCP" \
  --sequence-column enhancer_sequence
```

Use `--species-filter hg38` to restrict the enumerated `target_to_track` keys
to one assembly when the table mixes species.

### 2. Find real track names for your model

For a registered model-zoo name or a HuggingFace id, use `load_model`:

```python
from enhancerdesigner.models import load_model
load_model("BG-human-dilatedCNN").target_names  # list, or {species: list}
```

`load_model` only resolves registry/HF names — for a **local `.ckpt`** use the
architecture-specific loader instead (otherwise the path is misread as an HF id):

```python
from enhancerdesigner.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint
load_dilated_cnn_from_lightning_checkpoint("/data/zoo/V1_human_DCNN_2048.ckpt", map_location="cpu").target_names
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
# conf/eval/motor_cortex_enhancers.manifest.yaml
manifest:
  entry_type: validated_enhancer_eval
  enhancer_table: data/enhancers/motor_cortex_enhancers.csv
  coord_column: Coordinates
  species_column: Species
  enhancer_id_column: Enhancer ID
  target_column: Primary TCP
  fasta:
    hg38: /path/to/hg38.fa
    mm10: /path/to/mm10.fa
  # sequence_column: enhancer_sequence   # alternative to fasta
  species_filter: [hg38]                  # optional row filter
  # Optional: enable AUROC against an experimental hit-class column.
  class_column: Class
  positive_class_prefixes: [On_Target, Mixed_Target]
  metrics:
    - validated_enhancer_top1_accuracy
    - validated_enhancer_topk_accuracy
    - validated_enhancer_target_rank
    - validated_enhancer_specificity_ratio

  entries:
    - model: BG-human-dilatedCNN
      target_to_track:
        L5_ET: L5_ET_Adamts2
        Pvalb: [Pvalb_Calb1, Pvalb_Other]  # multiple tracks per label
        Vip:   null                         # skip
```

#### Comparing multiple models on the same table

Shared fields live directly under `manifest:`; the `entries:` list holds one
entry per model. Each entry typically only needs `model` and a
model-specific `target_to_track`, and may override any shared field; an
optional `name` labels it (defaulting to `model`). Tables
are combined across models (each row carries a ``model`` column), while
plots are namespaced under ``plots/<model_slug>/`` and an extra overlay
ROC at ``plots/roc_overall.png`` lets the models be compared on a single
figure (see [Outputs](#outputs) below).

```yaml
# conf/eval/motor_cortex_enhancers.manifest.yaml
manifest:
  entry_type: validated_enhancer_eval
  enhancer_table: data/enhancers/motor_cortex_enhancers.csv
  coord_column: Coordinates
  species_column: Species
  enhancer_id_column: Enhancer ID
  target_column: Primary TCP
  fasta: { hg38: /path/to/hg38.fa, mm10: /path/to/mm10.fa }
  class_column: Class
  positive_class_prefixes: [On_Target, Mixed_Target]

  entries:
    - model: BG-human-dilatedCNN
      target_to_track: { L5_ET: L5_ET_Adamts2, Pvalb: Pvalb_Calb1, Vip: Vip }

    - model: BG-human-enformer
      # Enformer's track names differ, so the mapping does too.
      target_to_track: { L5_ET: ENFORMER_TRACK_X, Pvalb: ENFORMER_TRACK_Y, Vip: ENFORMER_TRACK_Z }

    - model: /data/checkpoints/my_finetune.ckpt   # local Lightning checkpoint also works
      target_to_track: { L5_ET: L5_ET, Pvalb: Pvalb, Vip: Vip }
      batch_size: 4                               # per-entry override
```

Any shared field may be overridden inside a single `entries:` item (e.g.
`batch_size` above). `target_to_track` is treated as a regular field: an
entry that sets it replaces any shared mapping wholesale rather than
merging key-by-key.

When several checkpoints share the same `target_to_track` mapping, pass a
list as `model:` and the entry expands into one evaluation per checkpoint:

```yaml
  entries:
    - model:
        - /data/checkpoints/finetune_seed0.ckpt
        - /data/checkpoints/finetune_seed1.ckpt
        - /data/checkpoints/finetune_seed2.ckpt
      target_to_track: { L5_ET: L5_ET, Pvalb: Pvalb, Vip: Vip }
```

#### Mixing Stage 1 and validated-enhancer entries

A single manifest can request **both** evaluation modes — there is no need to
split them across files. Each entry carries its own `entry_type`; the evaluator
dispatches per entry and writes whichever artifact sets the entries produce
(Stage 1 → `summary.*`; validated-enhancer → `validated_enhancers__*` + plots).
`entry_type` defaults to `stage1` when omitted, so existing Stage 1 manifests
keep working unchanged.

Because the model is the thing you usually vary, put it **once** at the shared
`manifest` level. A shared `model` (string or list) is merged into every entry,
and a list fans **every** entry out across the models — so the cross-product of
{models} × {eval methods} runs from one compact config. An entry that sets its
own `model` overrides the shared one for itself.

```yaml
manifest:
  model:                                      # shared by every entry below
    - BG-human-dilatedCNN
    - /data/checkpoints/my_finetune.ckpt
  entries:
    - entry_type: stage1                      # model x dataset x split benchmarking
      name: bench
      dataset: single_species_toy
      splits: [test]

    - entry_type: validated_enhancer_eval     # rank metrics on validated enhancers
      name: motor_cortex
      enhancer_table: data/enhancers/motor_cortex_enhancers.csv
      target_column: Primary TCP
      sequence_column: enhancer_sequence
      target_to_track: { L5_ET: L5_ET, Pvalb: Pvalb, Vip: Vip }
```

The example above expands to four evaluations: each of the two models against
both the Stage 1 benchmark and the validated-enhancer table. (A shared
`target_to_track` must be valid for every shared model — list multiple models
this way when they share a track vocabulary; otherwise give each its own entry.)

`prepare_manifest` scaffolds such a file in one call. Pass the model(s) once with
`--model` (repeatable), then repeat `--stage1` / `--validated` (each a list of
`key=value` tokens) once per eval method, and point `--output-yaml` at the
destination:

```bash
uv run python -m enhancerdesigner.evaluation.prepare_manifest \
  --model BG-human-dilatedCNN \
  --model /data/checkpoints/my_finetune.ckpt \
  --stage1 dataset=single_species_toy splits=test name=bench \
  --validated csv=data/enhancers/motor_cortex_enhancers.csv \
              target_column="Primary TCP" fasta=hg38=/path/to/hg38.fa name=motor_cortex \
  --output-yaml conf/eval/combined.manifest.yaml
```

Validated-enhancer keys mirror the single-entry flags (`csv`, `target_column`,
`fasta` as `[SPECIES=]PATH` repeatable, `sequence_column`, `species_filter`,
`coord_column`, `species_column`, `enhancer_id_column`, `class_column`,
`batch_size`, `topk`, `name`, and `model` to override the shared one); Stage 1
keys are `dataset`, `splits`, `metrics`, `eval_species`, `name`, and `model`
(comma-separated lists). Omit `--model` and a per-entry `model=` to get a `model:
""` placeholder to fill in. Then fill the seeded `target_to_track` nulls and run
as usual.

#### Models with different track vocabularies (`model_groups`)

A single shared mapping only works when every model shares the same track names.
When you want to score architectures with **different** vocabularies on the same
table (e.g. two Enformer variants vs. two dilated CNNs), give a validated entry
`model_groups` instead of `model`: each group pairs the models that share a
vocabulary with the `target_to_track` they use. Every model expands into its own
evaluation carrying its group's mapping.

```yaml
manifest:
  entries:
    - entry_type: validated_enhancer_eval
      enhancer_table: data/enhancers/motor_cortex_enhancers.csv
      target_column: Primary TCP
      sequence_column: enhancer_sequence
      model_groups:
        - models: [enformer_a, enformer_b]
          target_to_track: { L5_ET: ENF_X, Pvalb: ENF_Y }
        - models: [dilatedcnn_1, dilatedcnn_2]
          target_to_track: { L5_ET: L5_ET, Pvalb: Pvalb }
```

`model_groups` is validated-enhancer only (Stage 1 has no mapping) and cannot be
combined with `model` on the same entry. To scaffold it, pass each group with
`--model-group` (comma-separated, repeatable); each `--validated` entry then gets
a `model_groups` block with a seeded null mapping **per group** to fill in, and
`--stage1` entries run across the flattened union of all grouped models:

```bash
uv run python -m enhancerdesigner.evaluation.prepare_manifest \
  --model-group enformer_a,enformer_b \
  --model-group dilatedcnn_1,dilatedcnn_2 \
  --validated csv=data/enhancers/motor_cortex_enhancers.csv \
              target_column="Primary TCP" fasta=hg38=/path/to/hg38.fa name=motor_cortex \
  --stage1 dataset=single_species_toy splits=test name=bench \
  --output-yaml conf/eval/grouped.manifest.yaml
```

#### Fair comparison across models with different cell types (`restrict_to_shared_targets`)

When the models you compare predict **different** sets of cell types, ranking
each enhancer's target against every model's full track set is unfair — a model
with more cell types has more distractors, so its top-1 / rank / specificity look
worse even on identical enhancers. Set `restrict_to_shared_targets: true` at the
shared `manifest` level to put every model on the same footing: the evaluator
intersects the cell types all models can predict (a label is "supported" when its
mapped track is in that model's `target_names`) and restricts **both** the scored
enhancers and the ranking candidate set to that shared set.

```yaml
manifest:
  model: [V1_human_DCNN, V1_macaque_DCNN, V1_mouse_DCNN]  # different cell-type subsets
  restrict_to_shared_targets: true
  entries:
    - entry_type: validated_enhancer_eval
      enhancer_table: data/enhancers/motor_cortex_enhancers.csv
      target_column: Primary TCP
      fasta: { hg38: /path/to/hg38.fa }
      target_to_track: { L2-3_IT: L2_3_IT, L5_ET: L5_ET, Pvalb: Pvalb, ... }
```

With the flag set, a mapped track that a given model lacks is **dropped (logged)
rather than raising** — so you can write one mapping covering the union of cell
types and let each model contribute only the ones it has. The run logs the shared
set and what each model drops; rows outside the shared set appear in
`validated_enhancers__skipped` with `drop_reason="not_shared_target"`.

`prepare_manifest` writes `restrict_to_shared_targets: true` **by default**, since
the common reason to build a multi-model manifest is to compare them fairly. Pass
`--no-restrict-to-shared-targets` to omit it — then each model ranks against its
full track set and every mapped track must exist in every model (validation is
strict). The library default for a hand-written manifest that omits the field is
`false`, so existing manifests are unaffected.

#### Sequence source

- **`fasta`** (default): a mapping from assembly name to FASTA path. For a
  single-assembly table you may use the single key `_default`; the
  `species_column` is then ignored. Sequences are fetched and centered to
  the model's `input_length`; rows whose region exceeds `input_length` or
  whose coordinates cannot be resolved are reported in
  `validated_enhancers__skipped` with `drop_reason="fetch_failed"`.
- **`sequence_column`**: when set, sequences come straight from this column and
  are centre-cropped/padded to `model.input_length` via `SequenceData` (same
  encoding path as inference), so length differences are handled rather than
  dropped. Rows whose value is not valid DNA are reported with
  `drop_reason="invalid_sequence"`. `fasta` and `coord_column` are not required
  in this mode.

With multi-track targets, metrics use the following semantics:

- **top-1 / top-k**: a row counts as correct if **any** of its target tracks is
  the argmax / appears in top-k.
- **target_rank**: the **best** (lowest-rank) target track is used.
- **specificity_ratio**: `max(target track scores) / mean(non-target scores)`.

When `class_column` is set, an extra `validated_enhancer_auroc` (and
per-cell-type mean) is computed from `best_target_score`, with positives
defined as rows whose class value starts with any prefix in
`positive_class_prefixes` (default: `["On_Target"]`). The confusion matrix
and min-gap plots restrict to positive rows.

### 4. Run

```bash
uv run python enhancerdesigner/evaluate.py eval=motor_cortex_enhancers.manifest
```

## Outputs

A single set of tables lives at the top of ``output_dir`` (every row carries
a ``model`` column so multi-model runs are easy to slice), while plots are
namespaced per model under ``output_dir/plots/``. The ``<model_slug>`` is
the entry's ``model`` value with non-alphanumeric characters replaced by
``_``; for path-like references the basename is used and any ``.ckpt``
suffix is stripped (e.g. ``BG-human-enformer`` stays as-is;
``/data/checkpoints/my_finetune.ckpt`` becomes ``my_finetune``).

Tables (parquet **and** CSV):

- ``validated_enhancers__per_row.{parquet,csv}`` — per-enhancer scores,
  ranks, predicted top-1 track and its target label
  (``predicted_top1_target_label``). The ``model`` column records the entry's
  ``model`` value verbatim.
- ``validated_enhancers__summary.{parquet,csv}`` — top-1 / top-k / rank /
  specificity metrics (and AUROC when ``class_column`` is set).
- ``validated_enhancers__skipped.{parquet,csv}`` — rows dropped, with
  ``drop_reason`` in ``{missing_coordinate, missing_sequence,
  invalid_sequence, unmapped_target, missing_class, fetch_failed,
  not_shared_target}``.

Plots:

- ``plots/<model_slug>/`` — per-model figures:
  ``confusion_target_vs_predicted.png``, ``min_gap_per_celltype.png``, and
  ``roc_overall.png`` / ``roc_per_celltype.png`` when ``class_column`` is set.
- ``plots/roc_overall.png`` — only when more than one model was run; an
  overlay of every model's overall ROC on the same axes.

In the CSV outputs, list-valued columns (e.g. ``target_tracks``) are joined with ``;``.

## Strict contract

Errors fire **before** inference:

- Every label in `target_column` **must** be a key in `target_to_track`.
- Every non-skip track value **must** exist in `model.target_names`.
- Either `fasta` or `sequence_column` **must** be set; declared FASTA paths
  must exist on disk.
- `null` or `[]` = skip those rows; missing sequence / missing coordinate /
  length mismatch / fetch failure = skipped automatically and recorded.
