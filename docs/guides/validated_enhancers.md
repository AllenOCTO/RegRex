# Validated enhancer evaluation

!!! tip "TL;DR"

    ```bash
    # 1. Scaffold a validated-enhancer manifest stub from the table. The CLI
    #    enumerates target_column and pre-seeds target_to_track for one entry with
    #    a `model` placeholder.
    uv run python -m regrex.evaluation.prepare_manifest \
      --csv data/enhancers/motor_cortex_enhancers.csv \
      --target-column "Primary TCP" \
      --fasta hg38=/path/to/hg38.fa \
      --fasta mm10=/path/to/mm10.fa \
      --output-yaml conf/eval/motor_cortex.manifest.yaml

    # 2. Find the model's track names to fill target_to_track. load_model accepts a
    #    registry name, HuggingFace id, local .ckpt path, or s3:// uri:
    uv run python -c "from regrex.models import load_model; print(load_model('/data/zoo/V1_human_DCNN_2048.ckpt').target_names)"

    # 3. Edit conf/eval/motor_cortex.manifest.yaml: set `model` and replace each
    #    `null` in target_to_track with the matching track name (or a list, or
    #    leave null to skip). To compare several models, add more `entries:` (or a
    #    shared `model:` list) and give them one `cohort` by hand — see below.
    # 4. Run evaluation.
    uv run python regrex/evaluate.py eval=motor_cortex.manifest output_dir=eval_output
    ```

    The CLI scaffolds a single-entry stub. To compare multiple models, hand-edit
    the manifest (copy the example in `conf/eval/`) or build it programmatically
    with the library functions, and declare a `cohort` so the models are scored
    on one matched population. See
    [Comparing multiple models](#comparing-multiple-models-on-the-same-table).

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

Example — first rows of `data/enhancers/motor_cortex_enhancers.csv`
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
  are reported as `drop_reason="missing_class"`. Set `class_column: Class` +
  `positive_class_prefixes: [On_Target]` in the manifest so the per-row
  `is_positive` flag and AUROC are computed. The `build_validated_enhancer_entry`
  library helper seeds these automatically when the table has a `Class` column.

## Workflow

### 1. Generate a manifest template

The prepare command writes a manifest YAML to
`conf/eval/<csv_stem>.manifest.yaml` (override with `--output-yaml`). It does
not modify the input CSV or write any derived sequence table.

You must supply either `--fasta` (one per assembly) or `--sequence-column`:

```bash
# Fetch sequences from FASTA at evaluation time (recommended)
uv run python -m regrex.evaluation.prepare_manifest \
  --csv data/enhancers/motor_cortex_enhancers.csv \
  --target-column "Primary TCP" \
  --fasta hg38=/path/to/hg38.fa \
  --fasta mm10=/path/to/mm10.fa

# Or: read sequences directly from a column in the CSV
uv run python -m regrex.evaluation.prepare_manifest \
  --csv data/enhancers/my_enhancers.csv \
  --target-column "Primary TCP" \
  --sequence-column enhancer_sequence
```

Use `--species-filter hg38` to restrict the enumerated `target_to_track` keys
to one assembly when the table mixes species.

### 2. Find real track names for your model

For a registered model-zoo name or a HuggingFace id, use `load_model`:

```python
from regrex.models import load_model
load_model("BG-human-dilatedCNN").target_names  # list, or {species: list}
```

`load_model` resolves a registry name, a HuggingFace id, a local `.ckpt` path,
or an `s3://` uri:

```python
load_model("/data/zoo/V1_human_DCNN_2048.ckpt").target_names  # local checkpoint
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
optional `name` labels it (defaulting to `model`) and must be unique across
the validated-enhancer entries. Tables
are combined across models (each row carries a ``model`` column), while
plots are namespaced under ``plots/<model_slug>/``. Comparison figures
that overlay models are drawn per cohort under ``plots/_cohorts/<cohort>/``,
because only a cohort's members are scored on one matched population (see
[Outputs](#outputs) below).

Declare a `cohort` to make the comparison head-to-head: every entry with the
same `cohort` name is scored only on the enhancer IDs retained by **all** of
them (a row one model cannot score, for example a fetch failure or a label it
has no track for, is dropped from the others as `not_shared_enhancer`), so the
metrics describe one matched population. Entries without a `cohort` are
independent jobs: each keeps its own rows, even when another entry in the same
manifest uses the same table. See [Independent jobs and matched
cohorts](#independent-jobs-and-matched-cohorts-cohort) below.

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
  cohort: motor_cortex_models   # one matched population across the entries below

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
list as `model:` and the entry expands into one evaluation per checkpoint. The
expanded entries inherit the item's `cohort`, so one declaration matches them:

```yaml
  entries:
    - model:
        - /data/checkpoints/finetune_seed0.ckpt
        - /data/checkpoints/finetune_seed1.ckpt
        - /data/checkpoints/finetune_seed2.ckpt
      cohort: seeds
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
      dataset: demo/single_species
      datamodule: demo/default
      splits: [test]

    - entry_type: validated_enhancer_eval     # rank metrics on validated enhancers
      cohort: motor_cortex                    # compare both models on one matched population
      enhancer_table: data/enhancers/motor_cortex_enhancers.csv
      target_column: Primary TCP
      sequence_column: enhancer_sequence
      target_to_track: { L5_ET: L5_ET, Pvalb: Pvalb, Vip: Vip }
```

The example above expands to four evaluations: each of the two models against
both the Stage 1 benchmark and the validated-enhancer table. (A shared
`target_to_track` must be valid for every shared model — list multiple models
this way when they share a track vocabulary; otherwise give each its own entry.)
Leave `name` off a fanned-out validated-enhancer entry: the expanded entries
are named after their model reference, and names must be unique.

Write such a file by hand (the structure above is the whole contract), or build
it programmatically with the library functions, which seed `target_to_track`
nulls and (for tables with a `Class` column) `class_column`/`positive_class_prefixes`
for you:

```python
from pathlib import Path

from regrex.evaluation.prepare_manifest import (
    build_stage1_entry,
    build_validated_enhancer_entry,
    prepare_evaluation_manifest,
)

entries = [
    build_stage1_entry(dataset="demo/single_species", datamodule="demo/default", splits=["test"], name="bench"),
    build_validated_enhancer_entry(
        csv_path=Path("data/enhancers/motor_cortex_enhancers.csv"),
        target_column="Primary TCP",
        fasta_map={"hg38": "/path/to/hg38.fa"},
    ),
]
# A shared `model` (string or list) is merged into every entry; a list fans each
# entry out across the models. Omit it to get a `model: ""` placeholder to fill in.
prepare_evaluation_manifest(
    entries,
    output_yaml=Path("conf/eval/combined.manifest.yaml"),
    shared={
        "model": ["BG-human-dilatedCNN", "/data/checkpoints/my_finetune.ckpt"],
        "cohort": "motor_cortex",
        "restrict_to_shared_targets": True,
    },
)
```

Then fill the seeded `target_to_track` nulls and run as usual.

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
      cohort: motor_cortex
      model_groups:
        - models: [enformer_a, enformer_b]
          target_to_track: { L5_ET: ENF_X, Pvalb: ENF_Y }
        - models: [dilatedcnn_1, dilatedcnn_2]
          target_to_track: { L5_ET: L5_ET, Pvalb: Pvalb }
```

`model_groups` is validated-enhancer only (Stage 1 has no mapping) and cannot be
combined with `model` on the same entry. To scaffold it programmatically, pass
`model_groups` to `build_validated_enhancer_entry`; each group gets a seeded null
mapping to fill in:

```python
from pathlib import Path

from regrex.evaluation.prepare_manifest import (
    build_validated_enhancer_entry,
    prepare_evaluation_manifest,
)

entry = build_validated_enhancer_entry(
    csv_path=Path("data/enhancers/motor_cortex_enhancers.csv"),
    target_column="Primary TCP",
    fasta_map={"hg38": "/path/to/hg38.fa"},
    cohort="motor_cortex",
    model_groups=[["enformer_a", "enformer_b"], ["dilatedcnn_1", "dilatedcnn_2"]],
)
prepare_evaluation_manifest([entry], output_yaml=Path("conf/eval/grouped.manifest.yaml"))
```

#### Independent jobs and matched cohorts (`cohort`)

A manifest often holds several validated-enhancer entries that are **not** one
comparison: the same model on two tables, a human and a mouse table with their
own filters, or a bigWig oracle next to a checkpoint. Such entries are
independent by default. Each is scored on its own rows and nothing in one entry
changes the population of another, even when their enhancer IDs happen to
overlap.

To compare models head-to-head, give the entries the same `cohort` name. Within a
cohort the evaluator keeps only the enhancer IDs retained by every member, so a
row that one model skips (`fetch_failed`, `unmapped_target`, ...) is removed from
the other members too, with `drop_reason="not_shared_enhancer"`. The members
must evaluate the same rows: they share `enhancer_table`, `enhancer_id_column`,
`target_column` and `restrict_to_shared_targets`, otherwise the manifest is
rejected before any model loads. The cohort's table must identify every row
once: a missing or repeated `enhancer_id_column` value is rejected before any
model loads, because two input rows with one ID cannot be matched as the same
enhancer, whichever of them a member's filters keep. An empty intersection is an
error naming the cohort and its entries. A manifest may declare several cohorts;
they do not interact.

```yaml
manifest:
  entry_type: validated_enhancer_eval
  enhancer_id_column: Enhancer ID
  target_column: Primary TCP
  entries:
    - model: [human_v1, human_v2]            # matched: scored on the IDs both retain
      cohort: human
      enhancer_table: data/enhancers/human.csv
      target_to_track: { L5_ET: L5_ET, Pvalb: Pvalb }
    - model: mouse_v1                        # independent: keeps every row it scores
      enhancer_table: data/enhancers/mouse.csv
      target_to_track: { L5_ET: L5_ET, Pvalb: Pvalb }
```

`validated_enhancers__row_accounting` reports, per entry, how many rows the table
had, how many were scored, how many survived the cohort match and how many
entered the metrics; the `cohort` column on every output table says which
population a row belongs to (see [Outputs](#outputs)).

#### Fair comparison across models with different cell types (`restrict_to_shared_targets`)

When the models you compare predict **different** sets of cell types, ranking
each enhancer's target against every model's full track set is unfair — a model
with more cell types has more distractors, so its top-1 / rank / specificity look
worse even on identical enhancers. Set `restrict_to_shared_targets: true` on a
cohort to put its members on the same footing: the evaluator intersects the cell
types all members can predict (a label is "supported" when its mapped track is in
that model's `target_names`) and restricts **both** the scored enhancers and the
ranking candidate set to that shared set. On an independent entry the flag
restricts the entry to the labels its own model supports.

```yaml
manifest:
  model: [V1_human_DCNN, V1_macaque_DCNN, V1_mouse_DCNN]  # different cell-type subsets
  cohort: v1_models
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

Set `restrict_to_shared_targets: true` together with `cohort` when building a
multi-model manifest to compare them fairly. When omitted the field defaults to
`false`: each model ranks against its full track set and every mapped track must
exist in every model (validation is strict), so existing manifests are unaffected.

#### Sequence source

- **`fasta`** (default): a mapping from assembly name to FASTA path. For a
  single-assembly table you may use the single key `_default`; the
  `species_column` is then ignored. Sequences are fetched and centred to
  the model's `input_length`; regions longer than `input_length` are
  centre-cropped. Rows that cannot be fetched (malformed or inverted
  coordinates, unknown assembly, chromosome missing from the FASTA or shorter
  than `input_length`, region beyond the chromosome end) are reported in
  `validated_enhancers__skipped` with `drop_reason="fetch_failed"`, and each
  row's reason is logged.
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
uv run python regrex/evaluate.py eval=motor_cortex_enhancers.manifest
```

## Outputs

A single set of tables lives at the top of ``output_dir`` (every row carries
a ``model`` column so multi-model runs are easy to slice), while plots are
namespaced per entry under ``output_dir/plots/``. The ``<model_slug>`` is
the entry's ``name`` (which defaults to its ``model``) with characters other
than letters, digits, ``.``, ``_`` and ``-`` replaced by ``_``; for path-like
names the basename is used and any ``.ckpt`` suffix is stripped (e.g.
``BG-human-enformer`` stays as-is; ``/data/checkpoints/my_finetune.ckpt``
becomes ``my_finetune``). When two entries would get the same slug, ignoring
case, only those entries are widened: first with the parent directory
(``c1/m_full`` and ``c2/m_full`` become ``c1_m_full`` and ``c2_m_full``;
``/runA/best.ckpt`` becomes ``runA_best``), then with the whole name, and
finally with a short digest of the name. A slug longer than 100 characters
keeps its first 89 characters plus a digest of the name. Entries never share a
plot directory.

Tables (parquet **and** CSV):

Every table starts with ``model`` (the entry's ``name``, which defaults to its
``model`` reference) and ``cohort`` (the entry's matched cohort, empty for an
independent entry). ``enhancer_id`` is written as text, so entries whose tables
use numeric and string IDs combine in one file.

- ``validated_enhancers__per_row.{parquet,csv}`` — per-enhancer scores,
  ranks, predicted top-1 track and its target label
  (``predicted_top1_target_label``); its ``enhancer_id`` values are the rows
  that entered the metrics.
- ``validated_enhancers__summary.{parquet,csv}`` — top-1 / top-k / rank /
  specificity metrics (and AUROC when ``class_column`` is set).
- ``validated_enhancers__skipped.{parquet,csv}`` — rows dropped, with
  ``drop_reason`` in ``{species_filter, missing_target, missing_coordinate,
  missing_sequence, invalid_sequence, unmapped_target, missing_class,
  fetch_failed, not_shared_enhancer, not_shared_target}``.
- ``validated_enhancers__row_accounting.{parquet,csv}`` — one row per entry:
  ``n_input_rows`` (rows in the enhancer table), ``n_scored_rows`` (after input
  filtering and scoring), ``n_matched_rows`` (after the cohort match; equal to
  ``n_scored_rows`` for an independent entry) and ``n_evaluated_rows`` (rows in
  the metrics). ``n_input_rows`` always equals ``n_evaluated_rows`` plus the
  entry's rows in the skipped table.

Plots:

- ``plots/<model_slug>/`` — per-entry figures:
  ``confusion_target_vs_predicted.png``, ``min_gap_per_celltype.png``, and
  ``roc_overall.png`` / ``roc_per_celltype.png`` when ``class_column`` is set.
  An independent entry (no ``cohort``) also gets
  ``accuracy_per_celltype_by_model.png``, its per-cell-type top-1 accuracy.
- ``plots/_cohorts/<cohort>/`` — one directory per declared cohort, comparing
  only that cohort's members on their matched rows:
  ``accuracy_per_celltype_by_model.png`` (one bar per member) and, when the
  cohort has more than one member and ``class_column`` is set,
  ``roc_overall.png`` (one curve per member). ``<cohort>`` is the cohort name
  with characters other than letters, digits, ``.``, ``_`` and ``-`` replaced
  by ``_`` and shortened like a long entry slug; two cohorts that would share a
  directory (for example ``pair A`` and ``pair_a``) are rejected when the
  manifest is loaded.

No figure compares entries from different cohorts, or an independent entry with
anything; compare those from the combined tables.

Each run redraws the comparison figures when it writes into an existing
``output_dir``. It first removes ``accuracy_per_celltype_by_model.png`` from
``plots/`` and from every directory directly under it, including those of
entries that were removed or renamed, and ``roc_overall.png`` from ``plots/``.
Under ``plots/_cohorts/`` it removes both figures from every cohort directory and
then any cohort directory left empty. A figure the run did not produce therefore
cannot sit beside its tables. Other files are left in place, including the
evaluator's per-entry figures for entries no longer in the manifest; use a fresh
``output_dir`` per experiment to keep those apart.

Cleanup never follows a symlink, so it cannot delete files outside
``output_dir``. If any path a comparison figure would be written through is a
symlink (``plots/`` itself, ``plots/_cohorts/``, a cohort directory, an independent
entry's directory, or the figure file), the run stops with an error before
drawing any comparison figure; the tables are already written.

In the CSV outputs, list-valued columns (e.g. ``target_tracks``) are joined with ``;``.

## Strict contract

Errors fire **before** inference:

- Every label in `target_column` **must** be a key in `target_to_track`.
- Every non-skip track value **must** exist in `model.target_names`.
- Either `fasta` or `sequence_column` **must** be set; declared FASTA paths
  must exist on disk.
- `null` or `[]` = skip those rows; missing sequence / missing coordinate /
  length mismatch / fetch failure = skipped automatically and recorded.
