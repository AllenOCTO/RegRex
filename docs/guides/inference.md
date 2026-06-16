# Inference

!!! tip "TL;DR"
    ```bash
    uv run python enhancerdesigner/inference.py \
        model=enformer_pretrained \
        data.file_path=/path/to/sequences.tsv \
        data.sequence_column=sequence \
        task=embeddings \
        name=inference_run
    ```

## Data handling

All Python-API inference flows in this guide funnel sequences through the
[`SequenceData`](../api/data.md#enhancerdesigner.data.sequence_data) and
[`GenomicData`](../api/data.md#enhancerdesigner.data.genomic_data)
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

Use the dedicated inference entry point (`conf/config_inference.yaml`) when your sequences are in TSV/CSV files.

Exactly **one task** is allowed per invocation — this avoids config collisions and makes
runs easier to reproduce. Outputs are written to `hydraruns/<name>/<date>/<time>/`.

### Embeddings

```bash
uv run python enhancerdesigner/inference.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    task=embeddings
```

### Contribution scores

```bash
uv run python enhancerdesigner/inference.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    task=contributions \
    contributions.method=saliency_map \
    contributions.n_sequences=10
```

### Seqlet discovery (motif patterns)

```bash
uv run python enhancerdesigner/inference.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    task=seqlets \
    seqlets.n_sequences=5
```

### Saturation mutagenesis (ISM)

By default runs on a 10 bp centred window. Use `start`/`end` to target a specific region.

```bash
# Default 10 bp centre window (fast smoke test)
uv run python enhancerdesigner/inference.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    task=saturation_mutagenesis

# Specific 200 bp region of interest
uv run python enhancerdesigner/inference.py \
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

### Variant effects (SAD)

```bash
# From a GWAS Catalog TSV
uv run python enhancerdesigner/inference.py \
    model=enformer_pretrained \
    task=variant_effects \
    variant_effects.gwas_file=/path/to/gwas.tsv \
    variant_effects.fasta_file=/path/to/hg38.fa

# From a VCF/BCF
uv run python enhancerdesigner/inference.py \
    model=enformer_pretrained \
    task=variant_effects \
    variant_effects.vcf_file=/path/to/variants.vcf \
    variant_effects.fasta_file=/path/to/hg38.fa
```

### Genomic region visualization

```bash
uv run python enhancerdesigner/inference.py \
    model=enformer_pretrained \
    data.file_path=/path/to/regions.tsv \
    task=genomic_region
```

### Motif marginalization

```bash
uv run python enhancerdesigner/inference.py \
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
from enhancerdesigner.data import SequenceData
from enhancerdesigner.models.enformer import EnformerWrapper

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
from enhancerdesigner.data import SequenceData
from enhancerdesigner.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint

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
from enhancerdesigner.models.enformer import load_enformer_from_lightning_checkpoint

model = load_enformer_from_lightning_checkpoint("/path/to/checkpoint.ckpt")
model.eval()
```

The rest of the inference workflow is the same as the pretrained Enformer example above.

## Batched inference

For large-scale inference, prefer the
[`SequenceData`](../api/data.md#enhancerdesigner.data.sequence_data) /
[`GenomicData`](../api/data.md#enhancerdesigner.data.genomic_data)
containers — they handle integer encoding, padding to `model.input_length`,
device transfers, and per-sequence metadata in one place. See the
[Sequence Containers guide](sequence-containers.md) for the full API.

```python
import torch
from enhancerdesigner.data import SequenceData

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

## Tutorial: ChromBPNet pretrained ENCODE models

`tutorials/chrombpnet_pretrained.py` demonstrates how to download and run pretrained
ChromBPNet models from [Synapse (syn59449898)](https://www.synapse.org/Synapse:syn59449898). It covers:

1. Installing the `synapse` optional dependency group
2. Authenticating with Synapse and downloading a model
3. Loading a Keras `.h5` nobias model into `ChromBPNetModel`
4. Profile + count inference on synthetic sequences
5. Gradient-based saliency maps via `forward_onehot()`
6. Using `load_model("chrombpnet-K562-ATAC")` from the model zoo

```bash
uv sync --group synapse --group notebooks
synapse login                                   # one-time authentication
uv run python scripts/download_chrombpnet_models.py --cell-types K562-ATAC --verify
uv run jupytext --to notebook tutorials/chrombpnet_pretrained.py
uv run jupyter notebook tutorials/chrombpnet_pretrained.ipynb
```

### Compatibility tests

Integration tests in `tests/integration/test_chrombpnet_synapse.py` verify that
every ENCODE + GSE267154 model loads correctly and produces valid outputs. They are
excluded from the normal test run and must be triggered explicitly:

```bash
uv sync --group synapse
synapse login                   # one-time, stores credentials in ~/.synapseConfig

# Run all 71 compatibility tests (downloads models on first run, then cached)
uv run --group synapse pytest tests/integration/test_chrombpnet_synapse.py -m integration -v

# Run tests for a single model
uv run --group synapse pytest tests/integration/test_chrombpnet_synapse.py -m integration -k "K562-ATAC" -v
```

See `enhancerdesigner.models.base.BaseModel` in the [API reference](../api/models.md) for full interface documentation.
