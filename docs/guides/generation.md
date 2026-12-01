# Sequence generation

!!! tip "TL;DR"
    ```bash
    uv run python regrex/generate.py \
        generator=ledidi_example \
        model=enformer_pretrained \
        loss@generator.method_params.output_loss=poisson \
        name=my_design
    ```

## Choose an optimizer in Python

Both methods use the same inputs and return a `GenerationResult`:

```python
from regrex.experiments import Generation

result = Generation(
    model=model,                       # a trained DilatedCNN for meaningful designs
    sequences=sequences,               # SequenceData, GenomicData or VariantData
    on_target=["cellA"],
    off_target="all",
    objective="composite_specificity",
    method="gradabeam",                # or "ledidi"
    max_iter=10,
    device="cpu",
    overrides=["generator.method_params.beam_size=8"],
    max_edits=6,
    n_candidates=8,
    seed=7,
    record_fill_context=True,
).run()
result.candidates[["rank", "objective_loss", "edit_count", "sequence"]]
result.loss_history
```

See the [executed sequence-design tutorial](../generated/tutorials/sequence_design.ipynb)
for a complete example: a supplied 200 bp sequence designed with both methods against
the public `AllenInstitute/BG-human-dilatedCNN` checkpoint on a CPU.

| Behavior | Ledidi | GrAdaBeam |
| --- | --- | --- |
| Method settings | `lr`, `batch_size`, input/output losses | `beam_size`, `max_rollout_len`, `mutations_per_sequence`, `exploration_alpha`, `use_pbt` |
| Candidates | Draws from the fitted distribution | Up to `n_candidates` retained beam members; at most `beam_size` |
| Hard budget | Filters final candidates, failing if none is feasible | Constrains expansions and validates retained candidates |
| Supported oracle | Existing supported generation models | Initially float32 DilatedCNN with standard PyTorch layers and fixed seeded context |
| History | Optimizer loss and edit diagnostics | Initialization plus each beam update, objective loss and edit diagnostics |

### Shared controls and Hydra overrides

`max_iter`, `device`, `seed` and `n_candidates` are shared Python arguments.
`max_iter` bounds each method's native iterations: a Ledidi optimizer step and a
GrAdaBeam beam-search round perform different amounts of work. Equal iteration
counts are not equal compute budgets. Candidate generation also remains method-specific.
A zero iteration budget is valid: Ledidi returns `loss_history=None`; GrAdaBeam retains
its initialization row. W&B records zero Ledidi steps without a final-loss summary.

Hydra owns the method defaults under `conf/generator/method/`. Omitting `max_iter`
or `device` preserves the selected preset's value. The shipped defaults are 1,000
Ledidi iterations and 10 GrAdaBeam rounds, with automatic device selection. The
executed record keeps the requested value as `device` and the actual device as
`executed_device`; a replay uses the requested value, so a run with automatic selection
on a GPU host replays on a host without one. Result tensors are detached and on the CPU,
including tensors inside dicts, lists and tuples of provider metadata. Custom objects,
such as a provider's own dataclass or the live loss in `method_params`, keep their
tensors where they are.
Examples may choose shorter explicit budgets.

Use `overrides` for method settings, following the training API's Hydra syntax.
Supported paths are `generator.max_iter`, `generator.device` and
`generator.method_params.*`; Ledidi loss presets can also be selected with
`loss@generator.method_params.input_loss=...` or `loss@generator.method_params.output_loss=...`.
For example:

```python
# Common controls stay explicit; the beam's search settings belong to GrAdaBeam.
design = Generation(
    model=model, sequences=sequences,
    on_target=["cellA"], off_target="all", objective="composite_specificity",
    method="gradabeam", max_iter=20, device="cpu", seed=7, n_candidates=4,
    overrides=[
        "generator.method_params.beam_size=8",
        "generator.method_params.max_rollout_len=4",
    ],
)
design.to_yaml("design.yaml")
```

The equivalent CLI controls are `generator.max_iter=20`, `generator.device=cpu`
and `generator.method_params.beam_size=8`. Exports contain the composed values,
so reopening a job does not depend on later changes to defaults. Model, input,
target and edit-window selections use their named arguments; overrides cannot
replace them. Setting the same field through an argument or parameter mapping
and an override raises an error, even if the values match.

`method_params` remains available for programmatic mappings and live Python loss
objects; no parameter classes are required. Live objects retain the documented
export restrictions. A `batch_size` override keeps its method-specific meaning:
Ledidi's optimization sampling batch or GrAdaBeam's scoring batch limit.

`max_edits` is a nonnegative integer cap. Alternatively, `max_edit_fraction`
resolves to `floor(fraction * design_length)`; specifying both is an error.
Budgets use each run's persistent original sequence, including restarts: A→C→G
counts one changed position and A→C→A counts zero. Protected positions, N and fill
remain fixed in GrAdaBeam independently of the cap. A zero budget returns the
original sequence when compatible with stage protection; no mutable positions returns the stage initialization. Both record a
stopping reason.
For staged restarts, protected bases retain their initialization values while
edits still count against the original sequence. If those protected edits consume
the entire budget, GrAdaBeam returns the initialization with
`no_feasible_mutations`; an insufficient budget is rejected before optimization.

Both optimizers search inside the cap rather than filtering a finished search.
GrAdaBeam prunes over-budget children; Ledidi projects every sampled batch onto
the allowance, reverting the edits its current distribution prefers least, so the
candidates it scores during optimization and the draws it returns afterwards are
the constrained ones. Either way the returned candidates are measured against the
cap once more, and an initialization that already exceeds it is refused before
optimization starts rather than silently repaired.

Ledidi does not automatically freeze fill in a padded starting sequence. Restrict
its editable region with `design_window=(start, end)` in Python, or list the fill
positions in `generator.method_params.input_mask` in CLI jobs.

GrAdaBeam requires an explicit experiment seed and fixed fill. Its upstream
`ModelWrapper` owns the bounded cache for one run; models, objectives and contexts
never share that cache. The integration pins upstream 0.2.1 at
`111589175d726a8c2bf3a2d06db820a189c2e13c` through `uv.lock`; install with `uv sync`.
Upstream accepts one rollout parent at a time. Increasing `batch_size` only changes
oracle scoring chunks, including initialization/history and final scoring. A smaller
last chunk contributes in proportion to its sequence count. The tutorial validates
a small CPU workload; no L40S/H200 throughput claim is made. Soft `loss_balance` and per-position trajectory capture
currently require Ledidi. Ledidi defaults to the same `l1` input-loss preset
as the CLI; `l=0` keeps that diagnostic out of the optimization objective unless
you explicitly set an edit penalty.

`mutations_per_sequence` must be positive and, after upstream rounds it to four
decimals, fall in `(0, mutable_position_count]`. Protected positions,
N and fill do not contribute to that count. This validation is skipped
when a zero budget, zero iterations or no mutable positions returns without sampling.
At a binding edit cap, feasible actions are sampled from the conditioned proposal;
PBT uses the original mixture likelihood for its exploration posterior. Adaptive
mutation rates use the bounded action count; initialization retains the configured
rate, as upstream does. These are actions, which can include repeated substitutions
at one position, rather than the final number of edits against the reference.

Both methods write the same record, candidate table, loss history and FASTA.
`result.config["generation"]` describes the method, resolved parameters and oracle
context in the same format for Python and CLI runs.
For GrAdaBeam, `input_loss` is the mean edit fraction diagnostic and
`total_loss` equals the minimized `output_loss`; its budget is a hard constraint.
Ledidi's input and total losses follow its configured loss composition.
The candidate table includes the requested budget, resolved edit allowance,
reference identity and actual edits. `ranking_loss` is the minimized score used
for ordering. Beam members have no stochastic `draw_index`. W&B loss metrics
use `generation_realtime__*` during execution and `generation__*` for history,
including `generation__component_loss__{name}` for each objective component.
Optimizer iteration is a separate plot axis, so history never rewinds W&B's step.

A self-contained command-line example uses the same engine:

```bash
WANDB_MODE=disabled uv run python regrex/generate.py \
    generator=gradabeam_example \
    generation_objective@generator.generation_objective=composite_specificity \
    data=generate/random data.length=128
```

### Optimizer configuration

Use `Generation(method="ledidi", method_params={...})` or select GrAdaBeam.
Hydra generator presets target `regrex.generating.generator.SequenceGenerator`, and optimizer options
live under `generator.method_params`.
Loss overrides use `loss@generator.method_params.input_loss` and
`loss@generator.method_params.output_loss`. Existing W&B dashboards should use
the shared `generation_realtime__*` and `generation__*` metric names.

An explicit `off_target=["cellB"]` scores only the named on-targets and
competitors. Other model outputs are excluded from the objective and saved
predictions. Use `off_target="all"` for all remaining outputs, or `"none"` for an
on-target-only objective. Names must be unique and the two groups must not overlap.
CLI target configs express a subset with `target_names`, `off_target_names`,
`sparsity_mode: zero` and `fuzzy_match: false`.

## What reaches W&B

A run always writes its sequences to its output directory. Uploading them to W&B
needs explicit consent for that run, and consent is off by default. An active W&B
run, or a project's visibility, is never treated as consent.

| Entry point | Consent for one run |
| --- | --- |
| Command line | `logger.upload_sequences=true` |
| Python | `Generation(..., upload_sequences=True)` |

Without consent, an active W&B run receives:

- per-iteration losses, objective components, edit counts and patience;
- GC content and base fractions of the designs during optimization;
- prediction heatmaps and per-track tables, whose rows hold predictions;
- summary tables and run-summary values;
- from the command line, the composed run config. Its inline sequences (`sequences`,
  `integer_encoded`) read `<withheld: upload_sequences is false>`, and file paths
  and genomic coordinates are kept.

A command-line run without consent also limits W&B's own capture: W&B records
neither the command line nor console output, either of which could carry a
sequence passed as an override or quoted in an error. Its hardware description is
skipped with the command line; the host name, git commit, Python version and
system-metric charts such as GPU use are still recorded.

With consent, the run also uploads:

- the `designed_sequences` artifact: `sequences.fasta` (the original and every
  candidate, with predictions and edits) and `candidates.csv` (the run record's
  candidate table). The per-candidate `designed_sequence*.txt` files,
  `sequence_evolution.txt` and `optimization_trajectory*.npz` stay on disk;
- from the command line, the run config with its inline sequences, plus W&B's
  usual system metadata and console output.

A run with W&B active logs which case applies when it starts. Consent is recorded
in the run's configuration but changes neither `run_id` nor candidate ids. It is
not carried into a replay: `to_yaml` writes `logger: null` and `from_yaml` composes without
consent, so a replay uploads only when asked again.

Everyone with access to the W&B project can read an uploaded artifact, and it stays
there until it is deleted in W&B. Making the project more visible later also exposes
artifacts that are already uploaded. Before consenting for proprietary or genomic
sequences, check the project's visibility and the applicable data policy.

The setting does not cover a W&B run a Python caller starts: what it sends itself,
such as `wandb.init(config=...)`, `wandb.log` or `wandb.save`, and what its own
settings capture. Such a run records the command line and console output unless
it is started with `settings=wandb.Settings(x_disable_meta=True, console="off")`.

## Compare methods in W&B

Use one project and the same checkpoint, starting sequence, objective, fill, seed
and edit budget for both methods. An active W&B run receives optimizer losses,
objective components, edit counts, heatmaps and tables from `Generation.run()`; the
sequences upload only with `upload_sequences=True` ([What reaches W&B](#what-reaches-wb)).
Authentication comes from your environment; keep tokens out of configurations.

```python
import wandb

for method in ("ledidi", "gradabeam"):
    with wandb.init(
        entity="<your-wandb-entity>",
        project="generation-duet-2026-11",
        name=f"{method}-seed-7",
        group="paired-design",
        config={"method": method, "seed": 7},
        settings=wandb.Settings(
            x_disable_meta=False,
            x_disable_stats=False,
            x_stats_sampling_interval=1.0,
        ),
    ):
        result = Generation(
            model=model,
            sequences=sequences,
            on_target=["cellA"],
            off_target="all",
            objective="composite_specificity",
            method=method,
            n_candidates=4,
            seed=7,
            record_fill_context=True,
        ).run()
        result.wandb_url
```

Set `max_iter` for the iteration budget and use Hydra overrides for method-specific search settings. Compare the saved candidates'
`ranking_loss` under a common objective, rather than treating the optimizers'
iteration counts or differently composed total losses as equivalent. Keep each
run's full generation record and checkpoint when sharing a replayable experiment.

W&B records machine details in `wandb-metadata.json` and samples CPU/GPU metrics
for the run's **System** view. Its default sampling interval is 15 seconds, so a
short run can finish without a system-metric sample. The example uses a one-second
interval and explicitly enables metadata and system metrics. Check the run's
files for `wandb-metadata.json`; with the W&B public API,
`run.history(stream="system", pandas=False)` returns sampled system metrics.

For strict GPU comparisons, configure float32 math before loading and running the
models, and record these settings in W&B:

```python
import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
```

With the public BG checkpoint, TF32 produced small prediction differences when
changing scoring batch size. Disabling it allowed saved predictions and fresh
single-candidate predictions to agree within `rtol=1e-4, atol=1e-5`. Check this
agreement for your model and record the precision settings alongside its revision.

The BG-human comparison runs both methods on `AllenInstitute/BG-human-dilatedCNN`;
log your own runs to `https://wandb.ai/<your-wandb-entity>/<project>`. It uses Astrocyte,
`SN_SOX6_Dopa` and `STRd_D1_Matrix_MSN` as separate targets. Each trial scores all
58 other cell types as competitors. Run artifacts include the pinned checkpoint
recipe, executable driver, saved generation record and predictions in a second
fixed context. Analysis runs contain paired comparison tables and downloadable
plots; each generation run has native CPU/GPU readings.

Inspect on-target gain, off-target activity and the target-versus-strongest-competitor
log gap together. A lower weighted loss can accompany higher off-target activity:
`MeanOnStrength` rewards continued activity gains after `AllOn` reaches its goal.
The BG comparison retains both the initial objective and a second configuration
with stronger suppression penalties. Optimizer iteration counts, batch sizes and
runtimes are recorded; these trials do not establish equal-compute performance.

For pretrained Enformer, use Ledidi and select matching assays across cell lines.
For example, target untreated K562 DNase tracks against untreated HepG2 and
GM12878 DNase tracks; keep treated K562 tracks out of that comparison. Use a fixed
fill seed during optimization, then evaluate the saved designs with another
fixed context to check context sensitivity. These are model-predicted activity
changes; experimental enhancer specificity requires separate validation.

## Python runs and CLI replay

The [sequence design tutorial](../generated/tutorials/sequence_design.ipynb) runs a
pretrained public checkpoint through `regrex.experiments.Generation`, compares the two
methods, inspects candidates and reopens saved results. Both entry points call the same
generation engine.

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
Python replay rejects CLI query settings, per-oracle target/competitor scopes,
fills/species, or frozen masks that its constructor cannot express; use the CLI to
replay those jobs. A global competitor subset may narrow differently across models
with different track inventories, including an empty local competitor set. It must
still reproduce each oracle's selected outputs and on-target prediction positions.
For partially overlapping target inventories, replay reconstructs a global target
order that preserves every recorded local order; conflicting local orders require
the CLI.
It also rejects recorded `initial_weights` without a recoverable tensor representation.
Separate initialization (`initialization_sequence_provider`) remains CLI-only for
both methods. `loss_balance` remains CLI-only and requires Ledidi. Python replay
rejects jobs declaring these features and records that executed them, instead of
silently restarting from the reference or changing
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
contain ordinary bases. It also governs edit counts in optimization histories, logging
and final candidates. Ledidi's edit penalties use these same biological positions;
fractional budgets still use the full design length.
The same mask is placed into the model window during optimization,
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

<div class="regrex-guide-intro" markdown="1">

<div markdown="1">

Generation uses [Ledidi](https://github.com/jmschrei/ledidi) or [GrAdaBeam](https://github.com/move37-labs/gradabeam) to optimize DNA sequences.
The outputs are model-guided candidates; they still need experimental testing.

The workflow:

1. A **sequence provider** generates an initial sequence (random, from file, or from a genomic region)
2. The sequence is padded to the model's input length (e.g., 196,608 bp for Enformer)
3. The selected optimizer modifies the design region to move model predictions toward the objective
4. Optimized sequences and history are saved

</div>

<figure class="regrex-pose" markdown="1">

![Professor Rex uses tweezers to place a block into a row on a lab bench](../assets/rex-edit-matched.png){ width="332" height="320" loading="lazy" }

<figcaption>Optimize predictions, then test the candidates.</figcaption>
</figure>

</div>

```console
Sequence Provider → Padding → Oracle (Model) → Optimizer → Designed Sequences
```

## Basic usage

First [set up W&B](../getting-started/installation.md#experiment-tracking-with-wb)
with your API key in `.env` and an account or team you can write to.

Design a 256 bp sequence targeting predicted DNase activity of **4.0 in HepG2**
and **0.0 in K562**. These are model-output targets, not measured activities:

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.method_params.output_loss=poisson \
    name=hepg2_high_k562_low
```

## Verify your installation

`generator=demo/ledidi` runs the whole pipeline on a small DilatedCNN defined inline
in the config. It needs no checkpoint, no download and no GPU, and finishes in a few
seconds on CPU. It logs to W&B by default; use the
[W&B setup instructions](../getting-started/installation.md#experiment-tracking-with-wb)
above. If you prefer not to log, that section also explains the optional opt-out:

```bash
uv run python regrex/generate.py \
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
    loss@generator.method_params.output_loss=poisson \
    name=single_model_generation
```

### Multi-model

Multi-model generation uses multiple oracle models simultaneously. An included example
uses two DilatedCNN models (human and macaque Basal Ganglia) from HuggingFace Hub:

```bash
uv run python regrex/generate.py \
    generator=ledidi_multi_model_example \
    loss@generator.method_params.input_loss=l1 \
    loss@generator.method_params.output_loss=poisson \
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
    loss@generator.method_params.output_loss=mse \
    name=custom_multi_model
```

For single-model configs, see `conf/generator/ledidi_example.yaml`.

## Target tracks

The example config (`conf/generator/ledidi_example.yaml`) targets two DNASE tracks. You can design for any of Enformer's 5,313 human output tracks. Remove the preset's targets with `~` before adding your own; `++` would merge your tracks into the preset's two:

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.method_params.output_loss=poisson \
    "~generator.target_configs.track_targets" \
    "+generator.target_configs.track_targets={DNASE_K562__ENCFF413AHU: 4.0, DNASE_GM12878__ENCFF915DFR: 0.0}" \
    name=k562_high_gm12878_low
```

Target values are the desired model predictions for each track. Tracks not listed are ignored (`sparsity_mode: ignore`).

## Key parameters

### Ledidi optimization

Defaults below come from the Ledidi method preset; generator examples can override them.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `generator.max_iter` | Maximum Ledidi optimization steps | `1000` |
| `generator.device` | Execution device | `null` (automatic) |
| `generator.method_params.lr` | Learning rate | `1.0` |
| `generator.method_params.n_samples` | Draws from the fitted best distribution, per repeat; `null` returns the retained optimization batch of `batch_size` candidates | `null` |
| `generator.method_params.batch_size` | Optimization sampling batch size | `16` |
| `generator.method_params.early_stopping_iter` | Stop if no improvement for N steps | `100` |
| `generator.method_params.min_improvement` | Minimum loss improvement threshold | `1e-4` |
| `generator.method_params.trajectory_interval` | Capture sampled pre-update states every N steps; iteration 1 is always included | `null` (off) |
| `generator.hard_edit_budget_fraction` | Strict cumulative edit cap relative to the natural input sequence, enforced while the designer samples | `null` (unbound) |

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
    loss@generator.method_params.output_loss=poisson \
    "~generator.target_configs.track_targets" \
    "+generator.target_configs.track_targets={DNASE_K562__ENCFF413AHU: 4.0, DNASE_GM12878__ENCFF915DFR: 0.0}" \
    name=k562_high_gm12878_low
```

## Using a custom model

### From a training checkpoint

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_from_checkpoint \
    model.checkpoint_path=/path/to/checkpoint.ckpt \
    loss@generator.method_params.output_loss=poisson \
    name=custom_model_generation
```

### Pretrained Enformer (default)

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.method_params.output_loss=poisson \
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

`generator.method_params.n_samples` means draws from the fitted best distribution,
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
`SequenceGenerator(..., seed=7)` to reproduce execution without changing the caller's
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
    loss@generator.method_params.output_loss=poisson \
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

### Edit penalties and the hard cap are different instruments

Ledidi's own equation is `output_loss + l * input_loss`. Upstream divides the
summed L1 input loss by twice the batch size, so `input_loss` is approximately
the mean number of edited positions per sampled sequence and `l` is a price per
edit, denominated in output-loss units. RegRex ships `l: 0` and balances edits
through `loss_balance` instead, where the edit term is a fraction of the soft
`edit_budget_fraction` rather than a count.

Either way a penalty only biases the search: it makes edits more expensive, and
no value of `l`, `loss_balance.output_weight` or any schedule bounds the discrete
number of edits a sampled sequence makes. Only `max_edits` and
`max_edit_fraction` do that, and they are measured on the final discrete
candidate, not on the soft proxy a penalty minimizes.

Set `generator.hard_edit_budget_fraction=0.1` to guarantee that returned
candidates change at most 10% of positions. The integer allowance is
`floor(fraction * sequence_length)`, so a fraction below one position rounds to
a zero allowance and the run reports the reference instead of a design. The hard
cap is independent of the soft `loss_balance.edit_budget_fraction`: Ledidi
enforces it while sampling, so a capped run returns candidates within the budget,
including with `l=0`, rather than designing freely and failing afterwards. It does
not guarantee that each returned candidate is the best one found during the search.
The final measurement still refuses a candidate above the cap, which
now only happens when protected positions themselves carry the over-budget edits.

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

Set `generator.method_params.trajectory_interval=N` to also write compressed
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
df[["design_id", "opt_DNASE_K562__ENCFF413AHU", "opt_DNASE_GM12878__ENCFF915DFR"]]

# Expand all oracle predictions into pred_0, pred_1, … columns
df_full = parse_design_fasta(
    "hydraruns/my_design/generated_sequences/sequences.fasta",
    expand_all_predictions=True,
)
```

See the `parse_design_fasta` [API reference](../api/utils.md) for all options.

## Architecture details

The generation pipeline uses these components:

- **`SequenceGenerator`** — orchestrates the workflow: sequence provider → oracle → Ledidi → results
- **`DesignOracle`** — wraps any `BaseModel` and delegates to `model.predict_on_design()` for padding + inference
- **`LedidiWithCallback`** — extends Ledidi with callback support and configurable early stopping
- **`LoggingWrapper`** — optional wrapper for real-time W&B logging during optimization

`SequenceGenerator` and `DesignOracle` live in `regrex.generating.generator`. Each optimization
method owns a module beside them (`_ledidi`, `_gradabeam`) and is selected through one lookup.
The files a run writes live in `_artifacts`, and the optional W&B reporting in `_reporting`,
which does nothing when no W&B run is active. `_upload_consent` decides what
`upload_sequences` lets leave the machine.
