# Inference

!!! tip "TL;DR"
    ```bash
    uv run python enhancerdesigner/inference.py \
        model=enformer_pretrained \
        data.file_path=/path/to/sequences.tsv \
        data.sequence_column=sequence \
        tasks=[embeddings] \
        name=inference_run
    ```

## CLI workflow (recommended)

Use the dedicated inference entry point (`conf/config_inference.yaml`) when your sequences are in TSV/CSV files.

### Minimal run

```bash
uv run python enhancerdesigner/inference.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    data.sequence_column=sequence \
    tasks=[embeddings] \
    name=inference_embeddings
```

### Run contribution scores

```bash
uv run python enhancerdesigner/inference.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    data.sequence_column=sequence \
    tasks=[contributions] \
    contributions.method=saliency_map \
    contributions.n_sequences=10 \
    name=inference_contributions
```

### Run both tasks in one pass

```bash
uv run python enhancerdesigner/inference.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    data.sequence_column=sequence \
    tasks=[embeddings,contributions] \
    name=inference_all
```

Outputs are written to `hydraruns/<name>/<date>/<time>/`.

## Python API workflow

Use the API directly when integrating inference into custom analysis scripts or notebooks.

## Pretrained Enformer

Load the official pretrained Enformer from HuggingFace and predict on a DNA sequence:

```python
import torch
from enhancerdesigner.models.enformer import EnformerWrapper
from enhancerdesigner.utils.sequence_encoding import seq_to_one_hot_torch

# Load pretrained model (downloads weights on first call)
model = EnformerWrapper.from_pretrained(
    model_name="EleutherAI/enformer-official-rough"
)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Encode a sequence (must be 196,608 bp for Enformer)
sequence = "ATCG" * 49152  # 196,608 bp
x = seq_to_one_hot_torch(sequence)  # shape: (196608, 4)
x = x.unsqueeze(0).to(device)       # shape: (1, 196608, 4)

# Predict
with torch.no_grad():
    predictions = model.forward_onehot(x)  # shape: (1, 896, 5313)

print(f"Output shape: {predictions.shape}")
print(f"Tracks: {len(model.target_names)}")
print(f"First 5 tracks: {model.target_names[:5]}")
```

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
from enhancerdesigner.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint
from enhancerdesigner.utils.sequence_encoding import seq_to_indices

# Load from checkpoint
model = load_dilated_cnn_from_lightning_checkpoint("/path/to/checkpoint.ckpt")
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Encode sequence (DilatedCNN uses integer encoding)
sequence = "ATCGATCG" * 264  # 2112 bp (check model.input_length for exact size)
indices = seq_to_indices(sequence)
x = torch.tensor(indices, dtype=torch.long).unsqueeze(0).to(device)  # (1, 2112)

# Predict
with torch.no_grad():
    predictions = model(x)  # shape: (1, 1, num_tracks)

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

For large-scale inference, process sequences in batches:

```python
import torch
from enhancerdesigner.utils.sequence_encoding import seq_to_indices

def batched_inference(model, sequences: list[str], batch_size: int = 32):
    """Run inference on a list of sequences."""
    model.eval()
    device = next(model.parameters()).device
    all_predictions = []

    for i in range(0, len(sequences), batch_size):
        batch_seqs = sequences[i : i + batch_size]
        # Integer-encode and stack
        indices = [seq_to_indices(seq) for seq in batch_seqs]
        x = torch.tensor(indices, dtype=torch.long).to(device)  # (B, L)

        with torch.no_grad():
            preds = model(x)  # (B, output_bins, num_tracks)
        all_predictions.append(preds.cpu())

    return torch.cat(all_predictions, dim=0)
```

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

See `enhancerdesigner.models.base.BaseModel` in the [API reference](../api/models.md) for full interface documentation.
