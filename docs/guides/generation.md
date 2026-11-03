# Sequence generation

!!! tip "TL;DR"
    ```bash
    uv run python regrex/generate.py \
        generator=ledidi_example \
        model=enformer_pretrained \
        loss@generator.ledidi_params.output_loss=poisson \
        name=my_design
    ```

## Python runs and CLI replay

The [sequence design tutorial](../generated/tutorials/sequence_design.ipynb) runs a tiny
real model through `regrex.experiments.Generation`, inspects candidates, and reopens
saved results. Both entry points call the same generation engine.

For a checkpoint-backed `regrex.Model`, export a configured `Generation` before running:

```python
experiment.to_yaml("jobs/design.yaml")
result = experiment.run()
```

```bash
uv run python regrex/generate.py --config-dir "$PWD/jobs" --config-name design
```

Export requires named objective/loss presets (or validated component recipes restored
by `from_yaml`) and an unchanged model loaded with
`Model.from_checkpoint`. Models with attached heads or selected output tracks must
first be saved as their own checkpoint. Exported jobs verify the oracle's weight and
structure fingerprints when loading, so replacing the source file cannot silently
change a replay.
Live models and losses remain usable in Python; export rejects inputs it cannot replay.
The job retains custom config search paths. `Generation.from_yaml(path, model=model,
sequences=sequences, config_dirs=[...])` can also recompose it in Python; omit
`config_dirs` to recover the saved search path (also retained in run records).
Python replay rejects CLI query settings, per-oracle fills/species, or frozen masks
that its constructor cannot express; use the CLI to replay those jobs. It also rejects
recorded `initial_weights` without a recoverable tensor representation.
Separate initialization (`initialization_sequence_provider`) and `loss_balance`
remain CLI-only: Python replay rejects jobs declaring these features and records
that executed them, instead of silently restarting from the reference or changing
the objective/edit-cost weighting. Older records without an explicit initialization-role
flag may require the original selected sequence to distinguish separate initialization
from differently encoded input digests; replay refuses an ambiguous replacement binding.

An omitted API seed is allocated once and recorded in `preview()` and the exported
job. A supplied fill without its own seed inherits that seed. `fill=None` is rejected
for short designs because its per-call padding draws from unrecorded entropy. Set
`record_fill_context=True` to retain exact oracle flanks for later re-prediction;
seeded fill alone does not guarantee identical context across different batch shapes.
Omitted API output directories are unique, including Python replays. Explicit output
directories may be replaced on reuse. An already-open result remains bound to its
publication: artifact access rejects a replaced or partially overwritten publication,
including another execution with the same run ID. Reopen the directory to use the new
result. Legacy records without an artifact manifest snapshot artifact bytes when opened.

For a multi-row source, `sequence_index` accepts Python indices, including `-1`, and
normalizes and validates them before execution or export. An exported CLI job contains
only the selected row; its local provider index is zero. `source_selection` separately
retains the original-container index so `Generation.from_yaml(..., sequences=original)`
selects the same row from exported jobs and completed Python or CLI records. Passing
a single-row container explicitly binds that row as the replacement start (local index zero).

The source container's `content_mask` is authoritative even where excluded positions
contain ordinary bases. The same mask is placed into the model window during optimization,
candidate scoring, re-prediction, selection and collection. Frozen positions preserve their
exact encoding, including N and padding, during sampling. Returned containers retain the
placed mask; pass both their `one_hot` and `content_mask` to a mask-aware model's
`forward_onehot` to reproduce scalar predictions **when fill is excluded**. With
`include_fill_in_signal=True`, the recorded query includes fill, so a masked forward
intentionally answers a different question. Use `result.predict(model)` to replay the
recorded query policy; keep the returned biological content mask unchanged. Binned
outputs still follow the model's
existing output-bin selection and reduction contract.

CLI jobs with numeric `track_targets` retain those track/value pairs under
`result.config["generation"]["track_targets"]`; they are not interpreted as threshold-free
on/off-target declarations. Replay such jobs through the CLI.

## How generation works

Generation uses [Ledidi](https://github.com/jmschrei/ledidi) to optimize DNA sequences.

The workflow:

1. A **sequence provider** generates an initial sequence (random, from file, or from a genomic region)
2. The sequence is padded to the model's input length (e.g., 196,608 bp for Enformer)
3. Ledidi iteratively modifies the design region to push the model's predictions toward target values
4. Optimized sequences and history are saved

```console
Sequence Provider → Padding → Oracle (Model) → Ledidi Optimization → Designed Sequences
```

## Basic usage

Design a 256 bp sequence that maximizes DNASE in HepG2 and minimizes it in HCT116:

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    name=hepg2_high_hct116_low
```

## Verify your installation

`generator=demo/ledidi` runs the whole pipeline on a small DilatedCNN defined inline
in the config. It needs no checkpoint, no download and no GPU, and finishes in a few
seconds on CPU. `WANDB_MODE=disabled` keeps it from needing W&B credentials too, since
`config_generate.yaml` logs to W&B by default:

```bash
WANDB_MODE=disabled uv run python regrex/generate.py \
    generator=demo/ledidi \
    generation_objective@generator.generation_objective=composite_specificity \
    data=generate/random data.length=128 \
    name=generation_demo
```

The oracle is randomly initialised, so the designed sequences carry no biological
meaning — use this to check an environment, a config change or a sweep layout, not to
design enhancers. What it does establish is that the pipeline works: the objective loss
falls, `cellA` rises while `cellC` falls, both constraints hold (only the central 64 bp
are edited, and at most 64 positions change), and the run writes a complete set of
artifacts:

```console
hydraruns/generation_demo/<date>/<time>/generated_sequences/
├── original_sequence.txt
├── designed_sequence_rank1.txt … designed_sequence_rank8.txt
└── sequences.fasta
```

Adding `--multirun seed=1,2` puts each job under its own `job0/`, `job1/` directory.

## Single-model vs multi-model generation

### Single-model (default)

Use top-level `model=...` and any generator config without embedded `models`.

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    name=single_model_generation
```

### Multi-model

Multi-model generation uses multiple oracle models simultaneously. An included example
uses two DilatedCNN models (human and macaque Basal Ganglia) from HuggingFace Hub:

```bash
uv run python regrex/generate.py \
    generator=ledidi_multi_model_example \
    loss@generator.ledidi_params.input_loss=l1 \
    loss@generator.ledidi_params.output_loss=poisson \
    name=multi_model_generation
```

In this mode, top-level `model=...` is ignored — models are defined in the generator config
under `models:`. See `conf/generator/ledidi_multi_model_example.yaml` for the full structure.

To create your own multi-model config, define a `models` list and a matching `target_configs` list
(one entry per model). Models can be loaded from HuggingFace Hub via `load_model`, or instantiated
directly from architecture-specific classes. For custom configs, use `hydra.searchpath`:

```bash
uv run python regrex/generate.py \
    hydra.searchpath=[file:///path/to/my/configs] \
    generator=my_multi_model_generator \
    loss@generator.ledidi_params.output_loss=mse \
    name=custom_multi_model
```

For single-model configs, see `conf/generator/ledidi_example.yaml`.

## Target tracks

The example config (`conf/generator/ledidi_example.yaml`) targets two DNASE tracks. You can design for any of Enformer's 5,313 human output tracks:

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    "++generator.target_configs.track_targets={DNASE\:K562__ENCFF413AHU: 4.0, DNASE\:GM12878__ENCFF915DFR: 0.0}" \
    name=k562_high_gm12878_low
```

Target values are the desired model predictions for each track. Tracks not listed are ignored (`sparsity_mode: ignore`).

## Key parameters

### Ledidi optimization

| Parameter | Description | Default |
|-----------|-------------|---------|
| `generator.ledidi_params.max_iter` | Max optimization steps | `2000` |
| `generator.ledidi_params.lr` | Learning rate | `0.1` |
| `generator.ledidi_params.n_samples` | Draws from the fitted best distribution, per repeat; `null` returns the retained optimization batch of `batch_size` candidates | `10` |
| `generator.ledidi_params.batch_size` | Batch size | `4` |
| `generator.ledidi_params.early_stopping_iter` | Stop if no improvement for N steps | `500` |
| `generator.ledidi_params.min_improvement` | Minimum loss improvement threshold | `1e-4` |
| `generator.ledidi_params.trajectory_interval` | Capture sampled pre-update states every N steps; iteration 1 is always included | `null` (off) |
| `generator.hard_edit_budget_fraction` | Strict cumulative edit cap relative to the natural input sequence | `null` (unbound) |

### Target configuration

| Parameter | Description | Default |
|-----------|-------------|---------|
| `generator.target_configs.track_targets` | Dict of track name → target value | *(config-dependent)* |
| `generator.target_configs.reduce` | How to reduce across output bins | `mean` |
| `generator.target_configs.padding_mode` | Padding for short sequences | `random` |
| `generator.target_configs.sparsity_mode` | How to handle unlisted tracks | `ignore` |

## Sequence providers

Control the starting sequence with the `data` config group:

| Config | Description |
|--------|-------------|
| `data=generate/random` | Random DNA sequence (default) |
| `data=generate/fasta` | Load from a FASTA file |
| `data=generate/region`| Extract from reference genome + BED coordinates |

Use the public sequence-provider exports in configs, for example
`_target_: regrex.data.RandomSequenceProvider`. Internal implementations live in
`regrex.data.inputs.sequences`. See the [Data API reference](../api/data.md) for details.

### Sequence from a fasta file

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    data=generate/fasta \
    data.file_path=/path/to/sequence.fa \
    loss@generator.ledidi_params.output_loss=poisson \
    "++generator.target_configs.track_targets={DNASE\:K562__ENCFF413AHU: 4.0, DNASE\:GM12878__ENCFF915DFR: 0.0}" \
    name=k562_high_gm12878_low
```

## Using a custom model

### From a training checkpoint

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_from_checkpoint \
    model.checkpoint_path=/path/to/checkpoint.ckpt \
    loss@generator.ledidi_params.output_loss=poisson \
    name=custom_model_generation
```

### Pretrained Enformer (default)

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    name=pretrained_generation
```

## Outputs

Each run writes into its own Hydra job directory, so nothing from a previous run or a
sibling sweep job is overwritten:

```console
hydraruns/<name>/<date>/<time>/
├── .hydra/                      # the exact composed config for this run
├── generate.log
└── generated_sequences/
    ├── original_sequence.txt
    ├── designed_sequence_sample1.txt   # or _rank1 — see "Sample or rank" below
    ├── designed_sequence_sample2.txt
    ├── sequences.fasta                 # all candidates, with predictions and edits
    └── sequence_evolution.txt          # only when W&B logging captured snapshots
```

Set `HYDRA_OUTPUT_DIR` to move `hydraruns/` elsewhere.

### Sample or rank

The candidate numbering says how the candidates were ordered, and the two cases mean
different things:

| `generation_objective` | Files | Meaning |
|---|---|---|
| not set (default) | `designed_sequence_sample{i}.txt` | Nothing scores the candidates, so they keep the order they were produced in: draws from the fitted distribution under `n_samples`, or the retained optimization batch per `n_repeats` restart. `sample1` is the first, **not** the best. |
| set | `designed_sequence_rank{i}.txt` | Scored by the objective and sorted best first, so `rank1` is the best candidate. |

A single candidate is always written as plain `designed_sequence.txt`. `sequences.fasta`
records the mode once as `>candidate order: sample|rank`, and `parse_design_fasta`
returns it as a `candidate_order` column.

`generator.ledidi_params.n_samples` means draws from the fitted best distribution,
taken after the best weights are restored; it costs `ceil(n_samples / batch_size)`
batches. Setting it to `null` returns the retained optimization batch instead: all
`batch_size` sequences from the iteration with the lowest mean total loss, kept
together, with none of them singled out as best. A run that never improves on its
starting point returns that one input sequence. All sampling derives from the run's
`seed`.

### Execution and record contracts

Reopen a saved run without loading its models:

```python
from regrex.generating import read_record

record = read_record("runs/design-a/generated_sequences")
record.candidates[["candidate_id", "objective_loss", "ranking_loss", "sequence"]]
```

The `generation` settings include full-precision `original_predictions` and
`initialization_predictions`, each retaining its `(1, C)` shape for reduced
predictions. `prediction_track_names` names their ordered track axis, matching
candidate prediction columns. Baseline-relative objectives use initialization
predictions; these equal the original predictions when no separate initialization
is supplied. Logging reuses the optimization forward pass, so changing logging
frequency does not change the sampled contexts or gradients.

The CLI passes the root `seed` to the engine. Direct Python callers can pass
`LedidiGenerator(..., seed=7)` to reproduce execution without changing the caller's
Python, NumPy or Torch streams. Without an explicit engine seed, generation inherits
and advances the caller's streams. The record captures their fingerprint **before**
providers, padding or optimization run. Built-in providers and unseeded fill use
named substreams derived from that starting state; a provider's explicit seed does
not reseed the optimizer. With `resample_each_call=False`, each oracle keeps its
first background throughout the run. With `True`, it advances deterministic call
seeds independently of other oracles, starting from the explicit or run-derived
fill seed. Repeating a seeded run reproduces the sequence of backgrounds as well
as the results. This applies to random fill, dinucleotide shuffling and quiet-locus
sampling with an offset range; a fixed genomic locus remains fixed.
Model construction happens before this boundary, so
borrowed model weights must also be held fixed for a reproducible comparison.

Run identity includes the executed settings, starting RNG state and realized designs
and predictions. Different stochastic outcomes cannot silently reuse candidate IDs;
equivalent seeded runs retain identity across output directories. Custom providers
and models must manage any independently owned random sources themselves; their
realized inputs and outputs still contribute to the record. This does not promise
identical numerical results across library versions or hardware.

`generation.yaml` keeps supplied configuration as provenance. Its `generation` block
is refreshed from execution, including resolved tracks, effective fill and species,
objective, optimizer parameters, oracle fingerprints and inputs. A supplied canonical block is retained as
`generation_provenance`; checkpoint declarations and replay information are preserved.
For sequence containers, the selected row and its authoritative content mask are
recorded from the actual provider, independently of nucleotide values.
Credential fields become Hydra mandatory values (`???`) before persistence and
identity hashing, including named callable defaults and partial arguments. Callables
whose argument names cannot be identified safely are rejected; credentials must be
supplied again for replay.

Each oracle's settings distinguish these axes:

| Field | Meaning for a selection `[2, 0]` |
| --- | --- |
| `track_indices` | Original oracle indices: `[2, 0]` |
| `target_names` | Biological names at original indices 2 and 0, in that order |
| `target_tracks` | Prediction-axis selection: `[2, 0]`; `null` means all oracle tracks |
| `on_target_prediction_indices` | Positions in this oracle's selected predictions: `[0, 1]` |

Prediction columns, objective inputs, FASTA output and reporting preserve this order.
When biological names overlap across oracles, CSV and FASTA use the same
`model_1/name`, `model_2/name` qualification; canonical per-oracle metadata retains
biological names and original indices.
Policies remain per oracle; a mixed-policy run has no single shared `off_target`
value. Records publish with a checksum commit file, and readers reject incomplete
replacements rather than combine one run's configuration with another run's data.

### Sweeps

A `--multirun` sweep gives every job its own directory under
`hydraruns/<name>/<date>/<time>/job<N>/`:

```bash
uv run python regrex/generate.py --multirun \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    seed=1,2,3 \
    name=my_sweep
```

## Normalized output/edit balance

Composite objectives already produce dimensionless output losses. To balance
those against edit pressure without a running or path-dependent scale, enable:

```bash
generation_objective@generator.generation_objective=composite_specificity \
loss_balance@generator.loss_balance=normalized \
generator.loss_balance.output_weight=0.9 \
generator.loss_balance.edit_budget_fraction=0.1
```

The total loss is `output_weight * output_loss + (1 - output_weight) *
(edit_fraction / edit_budget_fraction)`. For example, 5% edits use 0.5 of a
10% edit budget. The budget is a normalization scale, not a hard constraint;
a separate edit cap is required to guarantee a maximum. Fractions use the full
design length; positions frozen by `input_mask` remain in the denominator.
Scales are fixed for the stage, and trajectory capture remains off unless explicitly
enabled.
Normalized mode uses a differentiable summed-L1 edit-count proxy; the
configured `input_loss` remains reserved for canonical mode. Omitting
`loss_balance` preserves Ledidi's configured `input_loss`, `output_loss`, and
`l` equation exactly.

Set `generator.hard_edit_budget_fraction=0.1` to guarantee that returned
candidates change at most 10% of positions. The integer allowance is
`floor(fraction * sequence_length)`. This hard filter is independent of the
soft `loss_balance.edit_budget_fraction`; generation raises a clear error when
none of the sampled candidates satisfy the cap.

## Manual multi-stage design

A later stage can start from a previous result while retaining the natural
sequence as the persistent edit and budget reference. Keep `data` pointed at
the original sequence A and supply the stage-1 result B through the optional
initialization provider:

```bash
uv run python regrex/generate.py \
    data=generate/fasta \
    data.file_path=/path/to/original_A.fa \
    data@generator.initialization_sequence_provider=generate/fasta \
    generator.initialization_sequence_provider.file_path=/runs/stage1/generated_sequences/designed_sequence_rank1.txt \
    generator.initialization_sequence_provider.file_format=txt \
    generation_objective@generator.generation_objective=composite_specificity \
    generator.generation_objective.components.0.weight=0.2 \
    generator.generation_objective.components.2.weight=1.0 \
    loss_balance@generator.loss_balance=normalized \
    generator.loss_balance.edit_budget_fraction=0.1 \
    generator.hard_edit_budget_fraction=0.1
```

Stage 1 here sets a `generation_objective`, so its candidates are ranked and `rank1`
is the best one. Without an objective the stage-1 file to chain from is
`designed_sequence_sample1.txt`, which is only the first draw.

The objective baseline and its frozen scales are prepared from B. Ledidi also
initializes from B, while differentiable edit pressure, trajectory edit counts,
final ranking, and the hard cap remain cumulative from A. Change objective
components or weights between runs to implement stages such as “increase on
signal, then quiet off signal.” This is deliberate manual chaining rather than
a built-in stage scheduler.

Set `generator.ledidi_params.trajectory_interval=N` to also write compressed
`optimization_trajectory*.npz` archives. Each captured pre-update state includes
all sampled sequence indices, nucleotide probabilities, Ledidi weights, edit
counts, input/output/total losses, and named component losses when the configured
output loss exposes `component_per_sequence_losses()`. Trajectory capture requires
losses that can be decomposed per sampled sequence: the output loss must either
expose `per_sequence_loss()` and declare whether its scalar `forward` uses
`reduction: mean` or `sum`, or use `reduction: mean`/`sum` directly; the input
loss must likewise use `reduction: mean`/`sum`.
Iteration 1 is retained, then iterations divisible by
`N`; `null` keeps trajectory capture off.

### Parsing results

Use `parse_design_fasta` to load designed sequences into a DataFrame for analysis:

```python
from regrex.utils.generation_output_utils import parse_design_fasta

df = parse_design_fasta("hydraruns/my_design/generated_sequences/sequences.fasta")
df[["design_id", "edits", "designed_sequence"]].head()
```

Each row is one designed sequence, in the file's candidate order (`candidate_order`).
Optimized predictions are flattened into `opt_<track>` columns by default:

```python
# Per-track optimized predictions
df[["design_id", "opt_DNASE:K562__ENCFF413AHU", "opt_DNASE:GM12878__ENCFF915DFR"]]

# Expand all oracle predictions into pred_0, pred_1, … columns
df_full = parse_design_fasta(
    "hydraruns/my_design/generated_sequences/sequences.fasta",
    expand_all_predictions=True,
)
```

See the `parse_design_fasta` [API reference](../api/utils.md) for all options.

## Architecture details

The generation pipeline uses these components:

- **`LedidiGenerator`** — orchestrates the workflow: sequence provider → oracle → Ledidi → results
- **`DesignOracle`** — wraps any `BaseModel` and delegates to `model.predict_on_design()` for padding + inference
- **`LedidiWithCallback`** — extends Ledidi with callback support and configurable early stopping
- **`LoggingWrapper`** — optional wrapper for real-time W&B logging during optimization

All are defined in `regrex.generating.generator`.
