# Inference & Interpretation

!!! tip "TL;DR"
    Three entry points, each with a clear purpose:

    ```bash
    # Inference: embeddings
    uv run regrex-inference \
        data.file_path=sequences.tsv method=embeddings

    # Interpretation: attribution scores, seqlets, ISM, etc.
    uv run regrex-interpret \
        data.file_path=sequences.tsv method=contributions

    # Variant effect prediction: GWAS/VCF + reference FASTA
    uv run regrex-variant-effects \
        variant_effects.target_idx=0 \
        variant_effects.gwas_file=gwas.tsv \
        variant_effects.fasta_file=hg38.fa
    ```

## Overview

Post-training analysis is split into three entry points based on what you need:

| Entry point | Config | What it does |
|---|---|---|
| `inference.py` | `config_inference.yaml` | Run the model forward: extract embeddings |
| `interpret.py` | `config_interpret.yaml` | Understand the model: attribution scores, motif discovery, ISM |
| `variant_effects.py` | `config_variant_effects.yaml` | Predict variant impact: compare WT vs ALT predictions |

All outputs are written to `hydraruns/<name>/<date>/<time>/`.

## Data handling

All Python-API inference flows in this guide funnel sequences through the
[`SequenceData`](../api/reference/regrex.data.inputs.sequence_data.SequenceData.md) and
[`GenomicData`](../api/reference/regrex.data.inputs.genomic_data.GenomicData.md)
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

### Method configuration

Inference and interpretation select presets with `method=<preset>` from
`conf/method/`. The payload is flat: `cfg.method.name` identifies the runner kind and
`cfg.method.<parameter>` contains its settings. For example:

```yaml
defaults:
  - method: embeddings
  - _self_

method:
  pca:
    enabled: true
```

Use `method=embeddings method.pca.enabled=true` to select a preset and enable PCA.
Method parameters belong directly under `method`, without a preset-name wrapper.
The preset supplies `method.name: embeddings`; this is the runner kind, not the
preset filename. Standalone configs must supply the name explicitly.
Top-level method keys are validated against the canonical bundled
`conf/method/<runner>.yaml`, independent of external config search paths.
Custom preset filenames may reuse a known runner name with that runner's keys.
Data, model, seed, device, species, plot and output settings are shared
top-level configuration fields.

When extending `config_interpret`, select a different preset in `defaults`:

```yaml
defaults:
  - config_interpret
  - override method: seqlets
  - _self_

method:
  n_shuffles: 20
```

Changing only `method.name` retains the previous preset's parameters rather than
loading the selected runner's preset.

For interpretation, use `method=contributions method.num_baselines=20`.
Contributions and seqlets both select an inner algorithm with `method.algorithm`, but
the choices differ: `contributions` takes `saliency`, `integrated_gradients` or `ism`,
and `seqlets` takes `recursive` or `tfmodisco`.
For contributions, the default `method.backend=gradient` sets the number of shuffled
baselines with `method.num_baselines`; `method.n_shuffles` applies only with
`method.backend=tangermeme`.
Genomic visualization settings live under `method.visualization`.
Run the five interpretation methods with `interpret.py`, and embeddings with
`inference.py`. Dataset splitting has its own `data.split_config.method` setting.

### Inference: Embeddings

```bash
# From a TSV/CSV file
uv run regrex-inference \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    method=embeddings

# From a FASTA file
uv run regrex-inference \
    model=enformer_pretrained \
    data=inference/fasta \
    data.file_path=/path/to/sequences.fa \
    method=embeddings
```

### Interpretation: Contribution scores

```bash
uv run regrex-interpret \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    method=contributions \
    method.algorithm=saliency \
    method.n_sequences=10
```

The preset takes the same methods and options as
[`regrex.contributions`](../api/python-contracts.md#contribution-scores):
`method.algorithm` is `integrated_gradients` (default, as in Python), `saliency` or `ism`, and
`method.reduce_bins`, `method.bins`, `method.positions` (ISM), `method.baseline_type`,
`method.gap_handling`, `method.num_steps` and `method.num_baselines` (integrated gradients)
mean what they mean there. Sequence *i* uses baseline seed `seed + i` from the root `seed`,
as one Python call over all sequences would. `method.gap_handling=segment` (default)
shuffles each run of bases between N, padding and fill on its own, keeping every adjacent
pair of a dinucleotide-shuffled sequence; `join` shuffles across those gaps. See
[shuffled baselines](../api/python-contracts.md#contribution-scores) for what each keeps.
The default integrated gradients evaluates `(num_steps + 1) * num_baselines` path points per
sequence, 650 with the preset's 25 steps and 25 baselines, each with a forward and backward
pass; `saliency` needs one. Set `method.algorithm` explicitly in scripts whose cost or
output must stay fixed.

| Earlier `method.algorithm` | Now |
|---|---|
| `saliency_map` | `saliency` |
| `integrated_grad` | `integrated_gradients method.baseline_type=zeros` |
| `expected_integrated_grad` | `integrated_gradients` |
| `mutagenesis` | `ism` |

`method.targets` takes indices, `all`, a track name or a pattern searched in the track
names of the species the rows are predicted with: the root `species`, or
`data.species_column`. The preset has no separate `method.species`; rows from several
species of a per-species model raise, so run them one species at a time.

### Interpretation: Seqlet discovery (motif patterns)

```bash
uv run regrex-interpret \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    method=seqlets \
    method.n_sequences=5
```

### Interpretation: Saturation mutagenesis (ISM)

By default runs on a 10 bp centred window. Use `start`/`end` to target a specific region.

```bash
# Default 10 bp centre window (fast smoke test)
uv run regrex-interpret \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    method=saturation_mutagenesis

# Specific 200 bp region of interest
uv run regrex-interpret \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    method=saturation_mutagenesis \
    method.start=98304 \
    method.end=98504 \
    method.batch_size=64
```

Outputs per sequence: `saturation_mutagenesis_{i}.npy` (shape `(L_window, 4)`) and
`saturation_mutagenesis_{i}.png` (sequence logo).

Multi-GPU parallelism is automatic when multiple CUDA devices are visible.
Pin specific devices with `method.devices=[cuda:0,cuda:1]`.

### Variant effect prediction (SAD)

For in-memory Python results, use `regrex.score_variants(model, "variants.vcf",
fasta="hg38.fa", tracks=["track_name"])`. It returns paired REF and ALT predictions
and their difference; see the [variant effect tutorial](../generated/tutorials/variant_effect_prediction.ipynb).
To see where along the output a variant acts, `regrex.variant_profiles(model, variants[rows],
tracks=["track_name"])` returns REF and ALT in every output bin for the variants you select;
the command line draws its top-hit plots from the same profiles. Choose tracks explicitly for multi-track
models with `variant_effects.target_idx`. To average bins 2 and 3, set `variant_effects.bins=[2,4]`
and `variant_effects.reduce_bins=mean`. For a TSV with a `chrom:pos:ref:alt` column, pass its name
as `variant_effects.variant_col`.

By default, both interfaces sum all output bins. A single-track model selects its only track.
For multi-species models, Python requires an explicit `species`; the CLI preset defaults to
`species=human`. The Python batch size defaults to 32 variants and the CLI preset uses 8. On the command line,
`targets.txt` lists the selected model indices and names in the same order as the prediction
columns. Set `variant_effects.reference_assembly` to the assembly of your input FASTA
(for example, `GRCm39`) to record it in the `genome` column. The column is blank by default.

Both routes offer the same options:

- **Log2 fold change.** `effects.log2_fold_change(pseudocount=...)` in Python, or
  `variant_effects.log2_fold_change=true` (with `variant_effects.pseudocount`) on the command
  line, which adds a `log2fc_<track>` column. It needs positive predictions; for a model whose
  outputs can be zero or negative, compare with the difference instead.
- **Bins around the variant.** By default the predictions are summed over every output bin,
  which dilutes a local effect on a model with a long output. `variant_flank_bins=2` in Python,
  or `variant_effects.variant_flank_bins=2` on the command line, sums only the bin that holds
  each variant and two bins on each side. It needs a model that predicts a profile along the
  sequence.
- **Reverse-complement averaging.** `average_reverse_complement=True` in Python, or
  `variant_effects.average_reverse_complement=true` on the command line, also predicts the
  reverse complement of every window and averages the two predictions. This removes the
  model's strand bias for unstranded tracks and doubles the forward passes.
- **Skipped records.** Indels, records on a chromosome the FASTA lacks, and records whose REF
  allele disagrees with the FASTA are not scored. `effects.skipped` (and `VariantData.skipped`)
  counts them by reason. With `max_variants`, counting stops after the requested number of
  unique accepted alleles. If the input has no scoreable alleles, Python returns zero rows
  with the recorded skip counts. The CLI logs a warning and writes no prediction table or plots.

```bash
# From a GWAS Catalog TSV
uv run regrex-variant-effects \
    model=enformer_pretrained \
    variant_effects.target_idx=0 \
    variant_effects.gwas_file=/path/to/gwas.tsv \
    variant_effects.fasta_file=/path/to/hg38.fa

# From a VCF/BCF
uv run regrex-variant-effects \
    model=enformer_pretrained \
    variant_effects.target_idx=0 \
    variant_effects.vcf_file=/path/to/variants.vcf \
    variant_effects.fasta_file=/path/to/hg38.fa
```

### Interpretation: Genomic region visualization

```bash
uv run regrex-interpret \
    model=enformer_pretrained \
    data.file_path=/path/to/regions.tsv \
    method=genomic_region
```

### Interpretation: Motif marginalization

```bash
uv run regrex-interpret \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    method=marginalization
```

Each motif is centred on the sequence midpoint, and position testing centres it at
`input_length * fraction`. Motifs may contain N as a wildcard that keeps the sequence's own
base. The marginalization, seqlets and genomic-region methods, and `contributions` with
`backend=tangermeme`, run on tangermeme. Padding and N are held fixed, score zero and reach
the model as encoded, as in the native methods; tangermeme itself never sees them. Each
task hands the sequence container's content mask to mask-aware models.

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

# Predict. Pretrained Enformer has human and mouse heads, so name the species.
with torch.no_grad():
    predictions = model.forward_onehot(seqs.prepare_onehot(), species="human")  # (1, 896, 5313)

# target_names is keyed by species: {"human": [...], "mouse": [...]}
human_tracks = model.target_names["human"]
print(f"Output shape: {predictions.shape}")
print(f"Tracks: {len(human_tracks)}")
print(f"First 5 tracks: {human_tracks[:5]}")
```

Sequences shorter than `model.input_length` are centre-padded automatically;
longer sequences are centre-cropped. See the
[Sequence Containers guide](sequence-containers.md) for details.

### Working with specific tracks

```python
# Find tracks by name
dnase_tracks = [i for i, name in enumerate(human_tracks) if "DNASE" in name]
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
[`SequenceData`](../api/reference/regrex.data.inputs.sequence_data.SequenceData.md) /
[`GenomicData`](../api/reference/regrex.data.inputs.genomic_data.GenomicData.md)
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
| `dinucleotide_shuffle` | dinucleotide-shuffled copies of the design (composition-matched control); N and padding stay in place and split the shuffled runs |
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
uv run regrex-generate fill=dinucleotide_shuffle
```

For multi-model generation the preset is applied to every model; override individual
`generator.target_configs` entries when models need different contexts.

## Tutorial: DilatedCNN inference on brain cell types

`tutorials/dilated_cnn/dilated_cnn_inference.py` runs the pretrained `BG-human-dilatedCNN` on 1,000 held-out
regions downloaded from a public, checksum-pinned table, and compares its predictions with measured accessibility
in 59 basal ganglia cell types. It runs on a CPU in about a minute and covers:

1. Loading the model with `load_model` and the regions' sequences with `SequenceData.from_model`
2. Batched prediction with `forward_onehot`
3. Measured-versus-predicted scatter and per-cell-type correlation
4. Whether the model finds the cell type a region is specific to

To run it as a notebook:

```bash
uv sync --extra notebooks
uv run regrex-tutorials --output-dir tutorials/notebooks
uv run jupyter lab tutorials/notebooks/03_dilated_cnn/04_dilated_cnn_inference.ipynb
```

See `regrex.models.base.BaseModel` in the [API reference](../api/models.md) for full interface documentation.
