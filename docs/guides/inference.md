# Inference & Interpretation

!!! tip "TL;DR"
    Three entry points, each with a clear purpose:

    ```bash
    # Inference: plain predictions
    uv run python regrex/inference.py \
        data.file_path=sequences.tsv task=predict

    # Inference: embeddings
    uv run python regrex/inference.py \
        data.file_path=sequences.tsv task=embeddings

    # Interpretation: attribution scores, seqlets, ISM, etc.
    uv run python regrex/interpret.py \
        data.file_path=sequences.tsv task=contributions

    # Variant effect prediction: GWAS/VCF + reference FASTA
    uv run python regrex/variant_effects.py \
        variant_effects.gwas_file=gwas.tsv \
        variant_effects.fasta_file=hg38.fa
    ```

## Overview

Post-training analysis is split into three entry points based on what you need:

| Entry point | Config | What it does |
|---|---|---|
| `inference.py` | `config_inference.yaml` | Run the model forward: plain predictions (`task=predict`), embeddings (`task=embeddings`) |
| `interpret.py` | `config_interpret.yaml` | Understand the model: attribution scores, motif discovery, ISM |
| `variant_effects.py` | `config_variant_effects.yaml` | Predict variant impact: compare WT vs ALT predictions |

All outputs are written to `hydraruns/<name>/<date>/<time>/`.

## Data handling

All Python-API inference flows in this guide funnel sequences through the
[`SequenceData`](../api/data.md#regrex.data.sequence_data) and
[`GenomicData`](../api/data.md#regrex.data.genomic_data)
containers rather than building tensors by hand. The containers own:

- integer / one-hot encoding,
- centre-padding (or centre-cropping) to `model.input_length`,
- transfer to the model's device,
- per-sequence metadata (`metadata_df`, `metadata()`),
- memory-bounded batched iteration via `iter_onehot_batches`.

Build them with `SequenceData.from_model(...)` (DNA strings) or
`GenomicData.from_model(...)` (genomic coordinates + FASTA), then call
`prepare_onehot()` for a single padded tensor or iterate
`iter_onehot_batches(batch_size=...)` for batched runs. See the
[Sequence Containers guide](sequence-containers.md) for the full API and
multi-genome / metadata patterns.

## CLI workflow (recommended)

### Inference: Embeddings

```bash
# From a TSV/CSV file
uv run python regrex/inference.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    task=embeddings

# From a FASTA file
uv run python regrex/inference.py \
    model=enformer_pretrained \
    data=inference/fasta \
    data.file_path=/path/to/sequences.fa \
    task=embeddings
```

### Inference: Plain predictions

```bash
uv run python regrex/inference.py \
    model=dilated_cnn \
    data.file_path=/path/to/sequences.tsv \
    data.sequence_column=sequence \
    task=predict \
    predict.batch_size=16
```

Artifacts written to the run directory:

| File | Contents |
|---|---|
| `predictions.pt` | Raw `(N, output_bins, C)` tensor plus `target_names`, `species`, `bin_size`, `output_offset` |
| `predictions.tsv` | Tidy table — see the schema rules below |
| `predict_config.yaml` | Resolved `predict` options, model, species, and output geometry |

Table semantics are explicit, never a silent flatten:

- **scalar models** (`output_bins == 1`): wide table, one row per sequence,
  `sequence_index` + optional `sequence_id`/metadata columns + one column per
  track name. The bin axis is squeezed exactly once, here.
- **binned models** (`output_bins > 1`): long table, one row per
  (sequence, bin, target), with `bin_index`, `bin_start`, `bin_end`, `target`,
  and `prediction`. Bin coordinates are relative to the model input window.
    Center-cropped outputs include `output_offset = (input_length - output_bins * bin_size) // 2`:
    `bin_start = output_offset + bin_index * bin_size` and `bin_end = bin_start + bin_size`.

Explicit `sequence_id` columns (including FASTA record IDs) are preserved;
the metadata index is used only when no explicit ID column is present.

For multi-species models, `species=` is required and selects both the forward
head and the track names in the result.

### Python API: `predict_sequences`

The CLI task is a thin artifact layer over a pure compute core, so notebooks and
scripts share the same batching, device transfer, and result assembly:

```python
from regrex.models.prediction import predict_sequences

result = predict_sequences(
    model,                    # any BaseModel
    sequences,                # SequenceData, integer tensor (N, L), or DNA strings
    batch_size=16,
    species="human",          # required for multi-species models
    device="cuda",            # optional; model stays put when None
)

result.predictions            # (N, output_bins, C) tensor on CPU
result.target_names           # ordered track names for the selected head
result.to_frame()             # wide table (scalar) or long table (binned)
result.to_long_frame()        # always the long form
```

`predict_sequences` never touches Hydra, the filesystem, W&B, or plotting: it
runs under `eval()` + `torch.no_grad()` and returns a typed
`PredictionResult`.

A single DNA string is treated as one sequence, just like a one-element list.
An explicit `device=` moves the model and rebinds the container's batch destination
without changing the original container, its encoded sequences, or its metadata.

### Shorter interactive API: `regrex.load` + `RegRexModel`

For notebooks, `regrex.load(...)` resolves a model exactly like the CLI's
`model=` group (registry name, `s3://` URI, local `.ckpt`, or HuggingFace repo,
via the same `regrex.models.model_zoo.load_model`) and wraps it in a
`RegRexModel` — a thin, non-subclassing wrapper whose `.predict(...)` calls the
same `predict_sequences` core used above:

```python
import regrex

model = regrex.load("dilated_cnn_public")   # -> RegRexModel
result = model.predict(sequences, batch_size=16, species="human")
result.to_frame()
```

`regrex.load`/`regrex.RegRexModel` are resolved lazily, so `import regrex`
stays cheap even if you never call them.

### Config-driven runs: `InferenceExperiment`

`regrex/inference.py`'s `task=predict` path is a thin adapter over
`InferenceExperiment`, which composes the same Hydra config as the CLI, exposes
it as `experiment.config`, and can preview a run's inputs (model/data choices,
sequence count if already known, and any non-serializable live objects) before
touching a model or a sequence file:

```python
from regrex.experiments.inference import InferenceExperiment

experiment = InferenceExperiment.from_config(
    {"model": "dilated_cnn", "data.file_path": "sequences.tsv", "predict.batch_size": 16}
)
experiment.preview()          # metadata only — no weights or sequence files loaded
experiment.save_config("run_config.yaml")
result = experiment.run()     # -> InferenceExperimentResult(prediction, experiment_id, artifacts, provenance, ...)
result.prediction.to_frame()  # the same PredictionResult as predict_sequences()/RegRexModel.predict()
```

With an already-loaded `BaseModel` and sequences, `from_inputs()` builds the
configuration directly, without Hydra composition or a sequence file:

```python
experiment = InferenceExperiment.from_inputs(
    model=my_model,
    sequences=my_seqs,
    output="predictions/my_run",
    batch_size=16,
    species="human",
    show_progress=False,
)
experiment.preview()
experiment.save_config("run_config.yaml")
result = experiment.run()
result.prediction.to_frame()
```

Inputs may be a single DNA string, a sequence of strings, an integer tensor
`(N, L)`, or a compatible sequence container. The loaded model stays on its
current device. For single-species models, omit `species`. Set
`save_predictions=False` or `save_table=False` to disable either output;
configuration and provenance are still written. Construction and preview do
not run inference or create the output directory.

`preview()` reports injected models and sequences, including lists of DNA strings,
as preventing headless replay: these inputs are not stored by `save_config()`.
Supply them again when calling
`InferenceExperiment.from_config_file("run_config.yaml", model=my_model, sequences=my_seqs)`.
An already-loaded model and/or sequences can also be injected into an existing
configuration with `InferenceExperiment(config, model=my_model, sequences=my_seqs)`.

### Interpretation: Contribution scores

For a loaded `BaseModel` and sequence container, use the direct-input experiment API:

```python
from regrex.experiments.interpretation import InterpretationExperiment

experiment = InterpretationExperiment.from_inputs(
    model=my_model,
    seq_data=my_sequences,
    output="interpretation/my_run",
    task="contributions",
    task_options={"method": "saliency_map", "target_idx": 0, "n_sequences": 5},
)
experiment.preview()
experiment.save_config("interpretation_run.yaml")
result = experiment.run()
```

`from_inputs()` reads the selected bundled task preset, but does not load weights
or sequence files, move the model, run attribution, or create output directories.
`task` defaults to `contributions`; it also accepts `seqlets`,
`saturation_mutagenesis`, `marginalization`, and `genomic_region`. `task_options`
merges into that task's settings, including nested mappings; task-specific files
and metadata requirements still apply.

Supply `species` for multi-species models. Without `device`, the constructor
records the model's current device. `device="auto"` selects CUDA when available
at construction time, otherwise CPU; placement occurs on `run()`. Injected
sequence containers are rebound without changing the caller's container.

Results include provenance and the output directory. Task runners write their
own plots and other outputs; the artifact manifest lists provenance only.
Saved configs exclude the live inputs: reload with
`InterpretationExperiment(OmegaConf.load("interpretation_run.yaml"), model=my_model, seq_data=my_sequences)`
after importing `OmegaConf` from `omegaconf`.

The equivalent CLI contribution task is:

```bash
uv run python regrex/interpret.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    task=contributions \
    contributions.method=saliency_map \
    contributions.n_sequences=10
```

### Interpretation: Seqlet discovery (motif patterns)

```bash
uv run python regrex/interpret.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    task=seqlets \
    seqlets.n_sequences=5
```

### Interpretation: Saturation mutagenesis (ISM)

By default runs on a 10 bp centred window. Use `start`/`end` to target a specific region.

```bash
# Default 10 bp centre window (fast smoke test)
uv run python regrex/interpret.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    task=saturation_mutagenesis

# Specific 200 bp region of interest
uv run python regrex/interpret.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    task=saturation_mutagenesis \
    saturation_mutagenesis.start=98304 \
    saturation_mutagenesis.end=98504 \
    saturation_mutagenesis.batch_size=64
```

Outputs per sequence: `saturation_mutagenesis_{i}.npy` (shape `(L_window, 4)`) and
`saturation_mutagenesis_{i}.png` (sequence logo).

Multi-GPU parallelism is automatic when multiple CUDA devices are visible.
Pin specific devices with `saturation_mutagenesis.devices=[cuda:0,cuda:1]`.

### Variant effect prediction (SAD)

```bash
# From a GWAS Catalog TSV
uv run python regrex/variant_effects.py \
    model=enformer_pretrained \
    variant_effects.gwas_file=/path/to/gwas.tsv \
    variant_effects.fasta_file=/path/to/hg38.fa

# From a VCF/BCF
uv run python regrex/variant_effects.py \
    model=enformer_pretrained \
    variant_effects.vcf_file=/path/to/variants.vcf \
    variant_effects.fasta_file=/path/to/hg38.fa
```

`regrex/variant_effects.py` is a thin `@hydra.main` adapter over
`regrex.experiments.variant_effects.VariantEffectExperiment`, which itself delegates all
science to `regrex.inference_tasks.variant_effects.predict_variants`/`run_variant_effects`.
The same experiment is usable from Python without Hydra CLI overrides:

```python
from regrex.experiments.variant_effects import VariantEffectExperiment

experiment = VariantEffectExperiment.from_config(
    {"variant_effects.gwas_file": "gwas.tsv", "variant_effects.fasta_file": "hg38.fa"},
)
experiment.preview()          # metadata-only: no model weights or variant files loaded
result = experiment.run()     # writes the same TSV/ranking/plot artifacts as the CLI
```

With a loaded `BaseModel` and `VariantData`, use `from_inputs()` to build the
configuration directly:

```python
experiment = VariantEffectExperiment.from_inputs(
    model=my_model,
    variants=my_variants,
    output="variant_results/my_run",
    target_indices=[0, 1],
    batch_size=16,
    device="cpu",
)
experiment.preview()
experiment.save_config("variant_run.yaml")
result = experiment.run()
result.table
```

Construction and preview perform no I/O or prediction. `target_indices` accepts
a single index, a sequence of indices, or `None` for all tracks. Supply `species`
for multi-species models. When `device` is omitted, the constructor records the
model's current device; an explicit device (including `"auto"`) is applied at
run time. Config-driven runs also apply their configured device to injected
models, whether variants are supplied in memory or loaded from files.

Live-input runs return `VariantEffectResult` and write provenance, but do not
produce the file-backed runner's TSVs, rankings, or plots. Saved configuration
does not contain the injected model or variants; preview flags this limitation.
Reload with the same live inputs:

```python
from omegaconf import OmegaConf

reloaded = VariantEffectExperiment(
    OmegaConf.load("variant_run.yaml"), model=my_model, variants=my_variants
)
```

For a single already-loaded model and an in-memory variant without experiment
artifacts, use the interactive facade; it calls the same compute core:

```python
import regrex

model = regrex.load("BG-human-dilatedCNN")
result = model.predict_variant(variant)  # a VariantData with exactly one row
```

### Interpretation: Genomic region visualization

```bash
uv run python regrex/interpret.py \
    model=enformer_pretrained \
    data.file_path=/path/to/regions.tsv \
    task=genomic_region
```

### Interpretation: Motif marginalization

```bash
uv run python regrex/interpret.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    task=marginalization
```

## Python API workflow

Use the API directly when integrating inference into custom analysis scripts or notebooks.

## Pretrained Enformer

Load the official pretrained Enformer from HuggingFace and predict on a DNA sequence:

```python
import torch
from regrex.data import SequenceData
from regrex.models.enformer import EnformerWrapper

# Load pretrained model (downloads weights on first call)
model = EnformerWrapper.from_pretrained(
    model_name="EleutherAI/enformer-official-rough"
)
model.eval()
model = model.to("cuda" if torch.cuda.is_available() else "cpu")

# Wrap the sequence in a SequenceData container.  Geometry
# (input_length, bin_size, device) is taken from the model.
sequence = "ATCG" * 49152  # 196,608 bp
seqs = SequenceData.from_model(sequence, model=model)

# Predict
with torch.no_grad():
    predictions = model.forward_onehot(seqs.prepare_onehot())  # (1, 896, 5313)

print(f"Output shape: {predictions.shape}")
print(f"Tracks: {len(model.target_names)}")
print(f"First 5 tracks: {model.target_names[:5]}")
```

Sequences shorter than `model.input_length` are centre-padded automatically;
longer sequences are centre-cropped. See the
[Sequence Containers guide](sequence-containers.md) for details.

### Working with specific tracks

```python
# Find tracks by name
target_names = model.target_names
dnase_tracks = [i for i, name in enumerate(target_names) if "DNASE" in name]
print(f"Found {len(dnase_tracks)} DNASE tracks")

# Extract predictions for specific tracks
dnase_predictions = predictions[0, :, dnase_tracks]  # (896, n_dnase)

# Get center bin predictions (the bin covering the center of the input)
center_bin = predictions.shape[1] // 2  # bin 448
center_predictions = predictions[0, center_bin, :]  # (5313,)
```

## DilatedCNN from checkpoint

Load a DilatedCNN trained with this codebase:

```python
import torch
from regrex.data import SequenceData
from regrex.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint

# Load from checkpoint
model = load_dilated_cnn_from_lightning_checkpoint("/path/to/checkpoint.ckpt")
model.eval()
model = model.to("cuda" if torch.cuda.is_available() else "cpu")

sequence = "ATCGATCG" * 264  # any length — SequenceData will pad/crop to model.input_length
seqs = SequenceData.from_model(sequence, model=model)

with torch.no_grad():
    predictions = model.forward_onehot(seqs.prepare_onehot())  # (1, 1, num_tracks)

print(f"Output shape: {predictions.shape}")
print(f"Tracks: {model.target_names[:5]}")
```

## Enformer from checkpoint

Load an Enformer trained or finetuned with this codebase:

```python
from regrex.models.enformer import load_enformer_from_lightning_checkpoint

model = load_enformer_from_lightning_checkpoint("/path/to/checkpoint.ckpt")
model.eval()
```

The rest of the inference workflow is the same as the pretrained Enformer example above.

## Batched inference

For large-scale inference, prefer the
[`SequenceData`](../api/data.md#regrex.data.sequence_data) /
[`GenomicData`](../api/data.md#regrex.data.genomic_data)
containers — they handle integer encoding, padding to `model.input_length`,
device transfers, and per-sequence metadata in one place. See the
[Sequence Containers guide](sequence-containers.md) for the full API.

```python
import torch
from regrex.data import SequenceData

seqs = SequenceData.from_model(list_of_dna_strings, model=model)

all_preds = []
with torch.no_grad():
    for _start, _end, batch in seqs.iter_onehot_batches(batch_size=32, desc="Inference"):
        all_preds.append(model.forward_onehot(batch).cpu())
predictions = torch.cat(all_preds, dim=0)
```

For genomic regions, swap `SequenceData` for
`GenomicData.from_model(df, genome_path=..., model=model)`.

## Input/output conventions

All models follow the `BaseModel` interface:

**Input (integer-encoded):** `(B, L)` tensor, dtype `torch.long`

- A=0, C=1, G=2, T=3, N=4, padding=-1

**Input (one-hot):** `(B, L, 4)` tensor, dtype `torch.float32`, channels-last

- Standard bases: one-hot vectors
- N: `[0, 0, 0, 0]` (no information)
- Padding: `[0.25, 0.25, 0.25, 0.25]` (uniform)

**Output:** `(B, output_bins, num_tracks)` tensor

- Enformer: `output_bins=896`, `bin_size=128`
- DilatedCNN: `output_bins=1` (GAP pooling)

Use `model.forward(x)` for integer input (training path) or `model.forward_onehot(x)` for one-hot input (differentiable, used by generation).

## Filling short sequences at inference

To study how flanking context affects predictions, run a design shorter than the model's
`input_length` through `model.predict_on_design`, choosing how the flanks are filled with a
`FillConfig` (`regrex.utils.fill_strategies`). Strategies:

| strategy | flanks filled with |
| --- | --- |
| `pad_token` | uniform `ONEHOT_PAD` (`[0.25]*4`) |
| `N` | `ONEHOT_N` (`[0,0,0,0]`, no signal) |
| `random` | i.i.d. uniform A/C/G/T (seeded) |
| `dinucleotide_shuffle` | dinucleotide-shuffled copies of the design (composition-matched control) |
| `genomic` | the design's real genomic context from a FASTA |
| `quiet_locus` | sequence from a user-supplied silent/background region |

```python
from regrex.utils.fill_strategies import FillConfig

# x: (B, 4, design_length) one-hot, shorter than model.input_length
y, content_mask = model.predict_on_design(
    x,
    reduce="mean",
    fill=FillConfig(strategy="dinucleotide_shuffle", placement="center", seed=0),
    return_content_mask=True,   # (B, input_length) bool: True = insert, False = fill
)
```

Key points:

- **Placement**: `center` (default), `left`, or `right`. Non-`center` placement needs a
  model whose output spans the full input (`output_bins * bin_size == input_length`).
- **Reproducibility**: stochastic strategies (`random`, `dinucleotide_shuffle`) take a
  `seed`, which is logged. `genomic`/`quiet_locus` take their coordinates in
  `strategy_kwargs` (`genome`, `chrom`, `start`, `end`, `chrom_length`).
- **Generation**: fill is fixed within each optimization run by default, so prediction
    changes reflect insert edits. Run multiple seeds or background loci and compare results
    to measure context sensitivity. `resample_each_call=True` is an explicit experimental
    mode where context changes also contribute to the optimization signal.
- **Genomic coordinates**: `end - start` must equal the design length. Length-changing
    replacements require explicit indel semantics and are not supported here.
- **`include_fill_in_signal`**: for binned models, `None`/`False` pool only the insert
  bins (default); `True` pools all output bins including fill. Scalar/GAP models pool the
  whole window, so explicit `False` raises (masked pooling is a separate feature).
- **Minimum context**: models expose `min_input_length`; a window below the floor (e.g.
  AlphaGenome's 2048 bp pair-bias grid) raises with expected-vs-actual.

Generation composes seeded random fill by default. Select another preset with, for example:

```bash
uv run python regrex/generate.py fill=dinucleotide_shuffle
```

For multi-model generation the preset is applied to every model; override individual
`generator.target_configs` entries when models need different contexts.

## Tutorial: DilatedCNN inference on brain cell types

A complete tutorial demonstrating inference on brain cell type accessibility data is available in `tutorials/dilated_cnn_inference.py`. It covers:

1. Loading AnnData with 59 brain cell types
2. Loading a DilatedCNN from a Lightning checkpoint
3. Fetching genomic sequences from hg38
4. Batched inference with per-cell-type correlation analysis
5. Visualization (bar charts, scatter plots, heatmaps)

To run it as a notebook:

```bash
uv sync --group notebooks
uv run jupytext --to notebook tutorials/dilated_cnn_inference.py
uv run jupyter notebook tutorials/dilated_cnn_inference.ipynb
```

See `regrex.models.base.BaseModel` in the [API reference](../api/models.md) for full interface documentation.
