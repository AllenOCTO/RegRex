# Example 1: Inference with Pretrained Models

**Time to complete**: 15 minutes

Learn how to load pretrained Enformer models and make predictions on DNA sequences.

## What You'll Learn

- Load pretrained Enformer from HuggingFace
- Encode DNA sequences for model input
- Make batch predictions
- Interpret model outputs
- Process predictions for downstream analysis

## Prerequisites

- Enhancer Designer installed (see [Installation](../getting-started/installation.md))
- GPU recommended (but CPU works, just slower)
- 8GB+ RAM

## Step 1: Load Pretrained Model

Create a file `inference_example.py`:

```python
import torch
import numpy as np
from enhancerdesigner.models.enformer import load_pretrained_enformer
from enhancerdesigner.utils.sequence_encoding import one_hot_encode, one_hot_decode

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load pretrained Enformer model from HuggingFace
# This downloads ~500MB on first run, then caches locally
print("Loading pretrained Enformer model...")
model = load_pretrained_enformer(
    model_name="EleutherAI/enformer-official-rough",
    target_length=896,
    return_only_embeddings=False,
)
model = model.to(device)
model.eval()  # Set to evaluation mode

print(f"Model loaded successfully!")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
```

**What this does:**

- Downloads pretrained Enformer (human + mouse tracks)
- Model has ~244M parameters
- Outputs 896 bins × 5313 tracks (4675 human + 638 mouse)
- Cached in `~/.cache/huggingface/`

**Expected output:**

```console
Using device: cuda
Loading pretrained Enformer model...
Model loaded successfully!
Model parameters: 244,325,121
```

---

## Step 2: Encode DNA Sequences

Add sequence encoding:

```python
# Create example DNA sequences
# Enformer requires 196,608 bp input (1536 * 128)
sequence_length = 196_608

# Example 1: Random sequence
def generate_random_sequence(length):
    """Generate random DNA sequence."""
    bases = ['A', 'C', 'G', 'T']
    return ''.join(np.random.choice(bases, length))

# Example 2: Specific sequence (e.g., from FASTA)
# For this demo, we'll use a simple repeat pattern
def generate_pattern_sequence(pattern, length):
    """Generate sequence by repeating a pattern."""
    repeats = length // len(pattern) + 1
    return (pattern * repeats)[:length]

# Create sequences
seq1 = generate_random_sequence(sequence_length)
seq2 = generate_pattern_sequence("ATCGATCG", sequence_length)
seq3 = generate_pattern_sequence("GCTAGCTA", sequence_length)

print(f"Generated {3} sequences of length {sequence_length:,} bp")
print(f"Sequence 1 preview: {seq1[:50]}...")
print(f"Sequence 2 preview: {seq2[:50]}...")
print(f"Sequence 3 preview: {seq3[:50]}...")

# One-hot encode sequences
# Shape: [sequence_length, 4] where 4 is [A, C, G, T]
encoded_1 = one_hot_encode(seq1)
encoded_2 = one_hot_encode(seq2)
encoded_3 = one_hot_encode(seq3)

# Stack into batch: [batch_size, sequence_length, 4]
batch = torch.stack([encoded_1, encoded_2, encoded_3], dim=0)
batch = batch.to(device)

print(f"\nBatch shape: {batch.shape}")  # [3, 196608, 4]
print(f"Batch dtype: {batch.dtype}")    # float32
```

**Expected output:**

```console
Generated 3 sequences of length 196,608 bp
Sequence 1 preview: TGACTAGCATGCTAGCATGCTAGCATGCTAGCATGCTAGCATGCTAGC...
Sequence 2 preview: ATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG...
Sequence 3 preview: GCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTA...

Batch shape: torch.Size([3, 196608, 4])
Batch dtype: torch.float32
```

---

## Step 3: Make Predictions

Add prediction code:

```python
# Make predictions
print("\nMaking predictions...")
with torch.no_grad():  # No gradients needed for inference
    predictions = model(batch)

print(f"Predictions shape: {predictions.shape}")  # [3, 896, 5313]
print(f"Number of bins: {predictions.shape[1]}")   # 896
print(f"Number of tracks: {predictions.shape[2]}")  # 5313

# Predictions are in log space for Poisson loss
# Convert to actual predictions
predictions_actual = torch.exp(predictions)

# Get statistics
print(f"\nPrediction statistics:")
print(f"  Min: {predictions_actual.min().item():.4f}")
print(f"  Max: {predictions_actual.max().item():.4f}")
print(f"  Mean: {predictions_actual.mean().item():.4f}")
print(f"  Median: {predictions_actual.median().item():.4f}")
```

**Expected output:**

```console
Making predictions...
Predictions shape: torch.Size([3, 896, 5313])
Number of bins: 896
Number of tracks: 5313

Prediction statistics:
  Min: 0.0001
  Max: 142.5631
  Mean: 2.3451
  Median: 0.5432
```

---

## Step 4: Analyze Specific Tracks

Extract and analyze specific genomic tracks:

```python
# The pretrained model has 5313 tracks:
# - Tracks 0-4674: Human tracks (CAGE, ChIP-seq, DNase, etc.)
# - Tracks 4675-5312: Mouse tracks

# Example: Analyze first 10 human tracks for each sequence
num_tracks_to_show = 10

print(f"\nAnalyzing first {num_tracks_to_show} human tracks:")
for seq_idx in range(3):
    print(f"\nSequence {seq_idx + 1}:")
    seq_predictions = predictions_actual[seq_idx, :, :num_tracks_to_show]  # [896, 10]

    # Get mean activity across bins for each track
    mean_per_track = seq_predictions.mean(dim=0)  # [10]

    for track_idx, mean_val in enumerate(mean_per_track):
        print(f"  Track {track_idx}: mean={mean_val.item():.4f}")

# Find most active track for each sequence
print(f"\nMost active track per sequence:")
for seq_idx in range(3):
    seq_preds = predictions_actual[seq_idx]  # [896, 5313]

    # Sum across all bins to get total activity per track
    total_per_track = seq_preds.sum(dim=0)  # [5313]

    # Find most active track
    most_active_idx = total_per_track.argmax().item()
    max_activity = total_per_track[most_active_idx].item()

    species = "human" if most_active_idx < 4675 else "mouse"
    track_in_species = most_active_idx if species == "human" else most_active_idx - 4675

    print(f"  Seq {seq_idx + 1}: Track {most_active_idx} ({species} track {track_in_species}) = {max_activity:.2f}")
```

---

## Step 5: Extract Center Bin Predictions

The center of the sequence (bin 448) is often most relevant:

```python
# Extract center bin predictions (bin 448 out of 896)
center_bin = 896 // 2

print(f"\nCenter bin predictions (bin {center_bin}):")
for seq_idx in range(3):
    center_pred = predictions_actual[seq_idx, center_bin, :]  # [5313]

    print(f"\nSequence {seq_idx + 1}:")
    print(f"  Mean activity: {center_pred.mean().item():.4f}")
    print(f"  Max activity: {center_pred.max().item():.4f}")
    print(f"  Min activity: {center_pred.min().item():.4f}")

    # Top 5 tracks
    top5_values, top5_indices = center_pred.topk(5)
    print(f"  Top 5 tracks:")
    for rank, (idx, val) in enumerate(zip(top5_indices, top5_values), 1):
        species = "human" if idx < 4675 else "mouse"
        print(f"    {rank}. Track {idx.item()} ({species}): {val.item():.4f}")
```

---

## Step 6: Save Predictions

Save predictions for downstream analysis:

```python
import os

# Create output directory
os.makedirs("inference_outputs", exist_ok=True)

# Save predictions as numpy arrays
np.save("inference_outputs/predictions.npy", predictions_actual.cpu().numpy())

# Save metadata
metadata = {
    "num_sequences": batch.shape[0],
    "num_bins": predictions.shape[1],
    "num_tracks": predictions.shape[2],
    "sequence_length": sequence_length,
    "sequences": [seq1, seq2, seq3],
}

import json
with open("inference_outputs/metadata.json", "w") as f:
    json.dump({k: v for k, v in metadata.items() if k != "sequences"}, f, indent=2)

# Save sequences to FASTA
with open("inference_outputs/sequences.fa", "w") as f:
    for i, seq in enumerate([seq1, seq2, seq3], 1):
        f.write(f">sequence_{i}\n")
        f.write(f"{seq}\n")

print("\nOutputs saved to inference_outputs/:")
print("  - predictions.npy (predictions array)")
print("  - metadata.json (metadata)")
print("  - sequences.fa (input sequences)")
```

---

## Complete Script

Here's the complete runnable script:

```python
#!/usr/bin/env python3
"""
Complete inference example with pretrained Enformer.
Time to run: ~5-10 minutes (first run downloads model, ~2 min subsequent runs)
"""

import torch
import numpy as np
import json
import os
from enhancerdesigner.models.enformer import load_pretrained_enformer
from enhancerdesigner.utils.sequence_encoding import one_hot_encode

def generate_random_sequence(length):
    """Generate random DNA sequence."""
    bases = ['A', 'C', 'G', 'T']
    return ''.join(np.random.choice(bases, length))

def main():
    # Configuration
    sequence_length = 196_608
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    # Load model
    print("Loading pretrained Enformer model...")
    model = load_pretrained_enformer(
        model_name="EleutherAI/enformer-official-rough",
        target_length=896,
    )
    model = model.to(device)
    model.eval()
    print(f"Model loaded! Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Generate sequences
    print(f"\nGenerating 3 sequences of {sequence_length:,} bp...")
    sequences = [generate_random_sequence(sequence_length) for _ in range(3)]

    # Encode sequences
    print("Encoding sequences...")
    encoded = [one_hot_encode(seq) for seq in sequences]
    batch = torch.stack(encoded, dim=0).to(device)
    print(f"Batch shape: {batch.shape}")

    # Make predictions
    print("\nMaking predictions...")
    with torch.no_grad():
        predictions = model(batch)

    predictions_actual = torch.exp(predictions)
    print(f"Predictions shape: {predictions_actual.shape}")
    print(f"Mean activity: {predictions_actual.mean().item():.4f}")

    # Analyze center bin
    center_bin = 896 // 2
    print(f"\nCenter bin {center_bin} - Top 3 tracks per sequence:")
    for seq_idx in range(3):
        center_pred = predictions_actual[seq_idx, center_bin, :]
        top3_values, top3_indices = center_pred.topk(3)
        print(f"  Sequence {seq_idx + 1}:")
        for rank, (idx, val) in enumerate(zip(top3_indices, top3_values), 1):
            species = "human" if idx < 4675 else "mouse"
            print(f"    {rank}. Track {idx.item()} ({species}): {val.item():.4f}")

    # Save outputs
    os.makedirs("inference_outputs", exist_ok=True)
    np.save("inference_outputs/predictions.npy", predictions_actual.cpu().numpy())

    with open("inference_outputs/sequences.fa", "w") as f:
        for i, seq in enumerate(sequences, 1):
            f.write(f">sequence_{i}\n{seq}\n")

    print("\nDone! Outputs saved to inference_outputs/")

if __name__ == "__main__":
    main()
```

Save as `inference_example.py` and run:

```bash
uv run python inference_example.py
```

---

## Understanding the Output

**Model Output Shape: [batch_size, 896, 5313]**

- **batch_size**: Number of sequences (3 in this example)
- **896**: Number of bins across the sequence
  - Each bin covers 128 bp
  - Total coverage: 896 × 128 = 114,688 bp
  - Centered on input (196,608 bp input → 114,688 bp output)
- **5313**: Number of genomic tracks
  - 4675 human tracks (CAGE, ChIP-seq, DNase-seq, etc.)
  - 638 mouse tracks

**Bin Coverage:**

```console
Input sequence:  |------- 196,608 bp -------|
                     ↓
Output bins:         |---- 896 bins ---|
                      (114,688 bp coverage)
                     Each bin = 128 bp
```

**Center bin (bin 448)** corresponds to the center of your input sequence and typically has the most reliable predictions.

---

## Next Steps

- **Batch Processing**: Process multiple sequences efficiently
- **Custom Tracks**: Extract specific cell types or assays
- **Visualization**: Plot predictions across genomic regions
- **Real Sequences**: Load sequences from FASTA files

See the [Inference Guides](../guides/inference/loading-models.md) for more advanced techniques.

---

## Troubleshooting

### CUDA Out of Memory

```python
# Reduce batch size
batch = torch.stack([encoded_1], dim=0)  # Process one at a time

# Or use CPU
device = torch.device("cpu")
```

### Model Download Fails

```bash
# Manually download model
from transformers import AutoModel
AutoModel.from_pretrained("EleutherAI/enformer-official-rough")
```

### Import Errors

```bash
# Ensure all dependencies installed
uv sync
```

See the [Troubleshooting Guide](../reference/troubleshooting.md) for more solutions.
