# Interpretability Analyses

This module provides interpretability tools for analyzing enhancer-designer models, built on top of [tangermeme](https://github.com/jmschrei/tangermeme). These methods help you understand what your model has learned and which sequence features drive predictions.

## Overview

The interpretability module supports three main types of analysis:

1. **Attribution Analysis** - Identify which nucleotides are important for predictions
2. **Marginalization Analysis** - Test the effect of specific motifs on predictions
3. **Seqlets Analysis** - Discover and annotate important sequence patterns

## Choosing the Right Tool

The enhancerdesigner package provides two interfaces for interpretation:

### 1. `inference.py` - Streamlined analysis for single sequences or small batches

Best for:

- Quick exploratory analysis
- Well-defined sequences from a CSV/TSV file
- Running multiple independent tasks (embeddings, contributions, seqlets, genomic region visualization)

```bash
# First, prepare a TSV/CSV file with sequences (e.g., sequences.tsv with "sequence" column)
# Example format:
#   sequence
#   ACGTACGTACGT...
#   TTGGTTGGTTGG...

# Compute contributions with gradient-based methods (fast, works for any model)
uv run python enhancerdesigner/inference.py \
  data.file_path=sequences.tsv \
  task=contributions \
  contributions.backend=gradient \
  contributions.method=saliency_map

# Or use tangermeme backend (more robust for Enformer, requires more compute)
uv run python enhancerdesigner/inference.py \
  data.file_path=sequences.tsv \
  task=contributions \
  contributions.backend=tangermeme \
  contributions.n_shuffles=20

# Discover sequence patterns
uv run python enhancerdesigner/inference.py \
  data.file_path=sequences.tsv \
  task=seqlets \
  seqlets.motifs_file=data/motifs.meme

# Visualize genomic regions with annotations (requires chromosome, start, end columns)
uv run python enhancerdesigner/inference.py \
  data.file_path=regions.tsv \
  task=genomic_region \
  genomic_region.gtf_file=genes.gtf \
  genomic_region.bigwig_file=experiment.bw
```

### 2. `scripts/interpret_model.py` - Comprehensive batch analysis

Best for:

- Multiple sequences/targets
- Motif marginalization experiments
- Research workflows requiring custom analysis logic
- Processing full genomic regions with complex annotations

```bash
# Standard analysis (tests multiple targets, motif effects, position scanning)
uv run python scripts/interpret_model.py \
  analysis=interpret/standard

# Quick analysis preset (faster, fewer shuffles)
uv run python scripts/interpret_model.py \
  analysis=interpret/quick

# Override specific settings
uv run python scripts/interpret_model.py \
  analysis=interpret/standard \
  device=cuda \
  output_dir=my_analysis_output
```

### Comparison Tables

**Feature comparison:**

| Feature | `inference.py` | `scripts/interpret_model.py` |
|---------|---------------|------------------------------|
| Input format | TSV/CSV sequences, FASTA files | FASTA or Hydra config |
| Attribution backends | Gradient + Tangermeme | Tangermeme only |
| Seqlets discovery | ✓ | ✓ |
| Motif marginalization | ✗ | ✓ |
| Genomic region viz | ✓ | ✓ (more options) |
| Multi-target batching | One task per run | Multiple targets in one run |
| Best for | Quick analysis, exploration | Research workflows, batch processing |

**Attribution method comparison:**

| Method | Backend | Speed | Memory | Best For |
|--------|---------|-------|--------|----------|
| `saliency_map` | gradient | Fast | Low | Quick exploration, debugging |
| `integrated_grad` | gradient | Medium | Medium | More accurate than saliency |
| `deep_lift_shap` | tangermeme | Slow | High | Most robust, publication quality |

### Inference Pipeline Architecture

The inference system supports multiple data sources and tasks:

```text
┌─────────────────────────────────────────────────────────────┐
│                    inference.py main()                      │
│  1. Load model → 2. Load data → 3. Run tasks → 4. Save      │
└─────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
        ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
        │ Tabular  │    │   Zarr   │    │Synthetic │    │  FASTA   │
        │CSV/TSV   │    │ Genomic  │    │Generated │    │  file    │
        └──────────┘    └──────────┘    └──────────┘    └──────────┘
              │               │               │
              └───────────────┴───────────────┴───────────────┘
                              │
                    Sequences (N, L) int64
                              │
              ┌───────────────┼───────────────┬──────────────┐
              ▼               ▼               ▼              ▼
        ┌──────────┐    ┌──────────┐    ┌─────────┐   ┌─────────┐
        │Embeddings│    │Contrib.  │    │Seqlets  │   │ Genomic │
        │          │    │          │    │         │   │ Region  │
        └──────────┘    └──────────┘    └─────────┘   └─────────┘
```

**Task-specific workflows:**

**Contributions Task:**

```text
Sequences → One-hot encode → Attribution backend → Attributions (N, L, 4)
                                     │
                     ┌───────────────┴───────────────┐
                     ▼                               ▼
              Gradient Backend              Tangermeme Backend
              (saliency_map,                (deep_lift_shap with
               integrated_grad)              shuffled references)
```

**Seqlets Task:**

```text
Sequences → DeepLiftShap → Attributions → Seqlet discovery → JASPAR matching
                                                 │
                                 ┌───────────────┴────────────┐
                                 ▼                            ▼
                           Recursive method            TF-MoDISco method
                           (fast, new)                 (established)
                                 │                            │
                                 └────────────┬───────────────┘
                                              ▼
                                        Annotated seqlets CSV
```

### Quick Command Reference

```bash
# Run tasks in separate invocations — one task per run
uv run python enhancerdesigner/inference.py \
  data.file_path=sequences.tsv \
  task=embeddings

uv run python enhancerdesigner/inference.py \
  data.file_path=sequences.tsv \
  task=contributions

uv run python enhancerdesigner/inference.py \
  data.file_path=sequences.tsv \
  task=seqlets

# Use synthetic data for testing
uv run python enhancerdesigner/inference.py \
  data=inference/synthetic \
  data.n_sequences=10 \
  task=contributions

# Load from zarr genome dataset
uv run python enhancerdesigner/inference.py \
  data=inference/zarr \
  data.zarr_root=/path/to/dataset.zarr \
  data.test_chroms=[chr1,chr3] \
  task=embeddings

# Load from a FASTA file
uv run python enhancerdesigner/inference.py \
  data=inference/fasta \
  data.file_path=sequences.fa \
  task=embeddings
```

### Output Structure

```text
outputs/YYYY-MM-DD/HH-MM-SS/inference/
  ├── embeddings.npz              # (N, D) array + metadata
  ├── embeddings_umap.png         # If UMAP enabled
  ├── contributions.npz           # (N, L, 4) attributions + metadata
  ├── contributions_logo_*.png    # Logo plots per sequence
  ├── seqlets.csv                 # Discovered patterns with motif annotations
  ├── seqlet_motif_*.png          # Top motif visualizations
  └── genomic_region_*.png        # Multi-panel genomic plots
```

## 1. Attribution Analysis (DeepLIFT/SHAP)

### What it does

Attribution analysis assigns importance scores to each nucleotide in a sequence, revealing which positions drive the model's predictions. We use **DeepLIFT/SHAP**, which compares the model's predictions on your sequence to predictions on dinucleotide-shuffled background sequences.

### When to use it

- **Identify critical regulatory elements**: Find which parts of a sequence are most important for activity
- **Validate biological knowledge**: Check if the model focuses on known regulatory motifs
- **Debug model behavior**: Understand why the model makes specific predictions
- **Guide mutagenesis experiments**: Identify positions to test experimentally

### How it works

1. Creates background sequences by dinucleotide shuffling (preserves k-mer composition)
2. Computes gradients with respect to the input for both your sequence and backgrounds
3. Averages differences to get attribution scores per nucleotide
4. Positive scores: nucleotides that increase the prediction
5. Negative scores: nucleotides that decrease the prediction

### Example usage

```python
from enhancerdesigner.interpretation import deep_lift_shap, EnformerWrapper, load_model_from_checkpoint
from enhancerdesigner.utils.sequence_encoding import seq_to_one_hot_torch

# Load model
model = load_model_from_checkpoint('model.ckpt', model_config)
wrapped_model = EnformerWrapper(model, wrapper_config)

# Prepare sequence (batch, 4, length)
sequence = "ATCG..." * 50000
X = seq_to_one_hot_torch(sequence).unsqueeze(0)

# Compute attributions
attributions = deep_lift_shap(
    model=wrapped_model,
    X=X,
    target=0,  # Output index to analyze
    n_shuffles=20,  # More shuffles = more robust, but slower
    batch_size=1,
    random_state=42,
    device="cuda"
)

# Find most important positions
importance = attributions.abs().sum(dim=1)  # Sum across nucleotides
top_positions = importance.topk(10).indices
```

### Key parameters

- **`target`**: Output index to analyze. For multi-track models, specify which track to compute attributions for (e.g., `target=0` for the first output track). Set to `None` to use all outputs.
- **`n_shuffles`**: Number of background sequences to generate. More shuffles give more stable results but increase runtime. Typical values: 10-20.
- **`batch_size`**: Process this many sequences at once. Use 1 for large models to avoid OOM errors.
- **`random_state`**: Random seed for reproducibility.

### Interpreting results

The output has shape `(batch, 4, length)` with attribution scores for each nucleotide:

- **High absolute values**: Important positions
- **Positive values**: Nucleotides that increase the prediction
- **Negative values**: Nucleotides that decrease the prediction

To find important regions:

```python
# Sum absolute attributions across all 4 nucleotides
importance = attributions.abs().sum(dim=1)

# Find peaks
top_k = 20
top_positions = importance.squeeze(0).topk(top_k).indices
```

### Visualization

Use tangermeme's plotting tools to visualize attributions as sequence logos:

```python
from tangermeme.plot import plot_logo
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(12, 3))
plot_logo(attributions[0].cpu().numpy(), ax=ax, start=1000, end=1100)
ax.set_xlabel("Position")
ax.set_ylabel("Attribution Score")
plt.tight_layout()
plt.savefig("attributions.png")
```

**Example importance track visualization:**

<img src="../../interpretability_plots/importance_track.png" width="100%" alt="Importance track showing sum of absolute attributions across sequence">

*Sum of absolute attributions across the full sequence. Peaks indicate regions with high importance. Red dashed lines mark the top 5 most important positions.*

**Example attribution logo visualization:**

<img src="../../interpretability_plots/attribution_logo.png" width="100%" alt="Attribution logo visualization showing scores around an important region">

*Attribution scores visualized as a sequence logo around an important region. The height of each letter indicates its attribution score - taller letters have stronger effects on the prediction.*

### Performance tips

- **Memory**: Attribution analysis requires backpropagation through the entire model. For large models like Enformer, use `batch_size=1` and disable gradient checkpointing (handled automatically by `EnformerWrapper`).
- **Speed**: Start with fewer shuffles (5-10) for testing, then increase for final analysis.
- **GPU memory**: Clear cache before running: `torch.cuda.empty_cache()`

## 2. Marginalization Analysis

### What it does (Marginalization)

Marginalization tests the effect of specific motifs by substituting them into sequences and measuring the change in predictions. This is an **in silico mutagenesis** approach.

### When to use it (Marginalization)

- **Test motif function**: Does inserting a GATA motif increase expression?
- **Compare motif variants**: Which version of a motif has stronger effects?
- **Find optimal positions**: Where in the sequence does a motif have the strongest effect?
- **Validate model knowledge**: Does the model respond to known regulatory motifs?

### How it works (Marginalization)

1. Takes your input sequences and a motif (e.g., "GATAA")
2. Substitutes the motif at one or more positions in the sequence
3. Runs the model on both original and modified sequences
4. Returns predictions before and after substitution
5. You compute the effect as the difference in predictions

### Example usage (Marginalization)

```python
from enhancerdesigner.interpretation import marginalize

# Test GATA motif effect
y_before, y_after = marginalize(
    model=wrapped_model,
    X=X,
    motif="GATAA",  # Can also be one-hot encoded tensor
    start=100000,  # Position to substitute (None = center)
    batch_size=1,
    device="cuda"
)

# Compute effect size
effect = (y_after - y_before).mean()  # Average across positions/bins
max_effect = (y_after - y_before).abs().max()

print(f"Mean effect: {effect:.4f}")
print(f"Max effect: {max_effect:.4f}")
```

### Testing multiple positions

To find where a motif has the strongest effect, substitute it at multiple positions:

```python
motif = "GATAA"
positions = [50000, 100000, 150000]  # Test at three positions
effects = []

for pos in positions:
    y_before, y_after = marginalize(
        model=wrapped_model,
        X=X,
        motif=motif,
        start=pos,
        device="cuda"
    )
    effect = (y_after - y_before).mean()
    effects.append(effect.item())
    print(f"Position {pos}: effect = {effect:.4f}")

best_position = positions[np.argmax(np.abs(effects))]
print(f"Strongest effect at position {best_position}")
```

### Key parameters (Marginalization)

- **`motif`**: Either a string (e.g., "GATAA") or a one-hot encoded tensor of shape `(4, motif_length)`
- **`start`**: Position to substitute the motif. If `None`, substitutes at the center of the sequence.
- **`batch_size`**: Number of sequences to process at once.

### Interpreting results (Marginalization)

Returns `(y_before, y_after)` where:

- `y_before`: Model predictions on original sequences
- `y_after`: Model predictions after motif substitution

The effect size is the difference:

```python
effect = y_after - y_before
```

- **Positive effect**: Motif increases the prediction
- **Negative effect**: Motif decreases the prediction
- **Near-zero effect**: Motif has little impact

### Common use cases

**Test individual motifs:**

```python
motifs = ["GATAA", "CACGTG", "CAGCTG"]
for motif in motifs:
    y_before, y_after = marginalize(model, X, motif, start=100000)
    effect = (y_after - y_before).mean()
    print(f"{motif}: effect = {effect:.4f}")
```

**Find optimal position:**

```python
# Test motif sliding across sequence
seq_length = 196608
window_size = 10000
positions = range(0, seq_length, window_size)

effects = []
for pos in positions:
    y_before, y_after = marginalize(model, X, "GATAA", start=pos)
    effects.append((y_after - y_before).mean().item())

import matplotlib.pyplot as plt
plt.plot(positions, effects)
plt.xlabel("Position")
plt.ylabel("Effect of GATAA motif")
plt.savefig("motif_position_scan.png")
```

**Compare motif variants:**

```python
gata_variants = ["GATAA", "GATAAG", "AGATAA", "GATAG"]
for variant in gata_variants:
    y_before, y_after = marginalize(model, X, variant)
    effect = (y_after - y_before).mean()
    print(f"{variant}: {effect:.4f}")
```

## 3. Seqlets Analysis

### What it does (Seqlets)

Seqlets analysis discovers and annotates important sequence patterns (seqlets) from attribution scores. It identifies regions with high attribution and matches them to known motifs from a database.

### When to use it (Seqlets)

- **Discover important patterns**: Find recurrent sequence patterns the model responds to
- **Annotate regulatory elements**: Match important regions to known transcription factor motifs
- **Compare across sequences**: Identify common elements across multiple enhancers
- **Validate model learning**: Check if the model learned biologically relevant motifs

### How it works (Seqlets)

1. Takes attribution scores from DeepLIFT/SHAP analysis
2. Identifies contiguous regions with high attribution (seqlets)
3. Matches seqlets to known motifs from a MEME file
4. Returns seqlet coordinates and motif annotations

### Example usage (Seqlets)

```python
from enhancerdesigner.interpretation import analyze_seqlets

# First, compute attributions (see Attribution Analysis section)
attributions = deep_lift_shap(model, X, target=0)

# Analyze seqlets and match to known motifs
seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
    X_seq=X.permute(0, 2, 1),  # (batch, length, 4)
    X_attr=attributions.permute(0, 2, 1),  # (batch, length, 4)
    motifs_file="data/jaspar_motifs.meme"
)

print(f"Found {len(seqlets)} seqlets")

# Examine top seqlets
for i in range(min(10, len(seqlets))):
    row = seqlets.iloc[i]
    print(f"Seqlet {i}: position {row['start']}-{row['end']}")
    if motif_idxs is not None:
        print(f"  Best match: Motif {motif_idxs[i]}, p-value {motif_pvalues[i]:.2e}")
```

### Input format

The function expects:

- **`X_seq`**: Original sequences as tensor of shape `(batch, length, 4)` (one-hot encoded)
- **`X_attr`**: Attribution scores of shape `(batch, length, 4)`
- **`motifs_file`**: Path to MEME-formatted motif database

Note the dimension order: `(batch, length, features)` not `(batch, features, length)`.

### Output format

Returns a tuple:

1. **`seqlets`**: pandas DataFrame with columns:
   - `example_idx`: Which sequence in the batch
   - `start`: Start position of seqlet
   - `end`: End position of seqlet
   - `attribution`: Total attribution in this region
   - `p-value`: Statistical significance

2. **`motif_idxs`**: Index of best-matching motif for each seqlet (or `None` if annotation fails)

3. **`motif_pvalues`**: P-values for motif matches (or `None` if annotation fails)

### Creating a motif database

You can use motifs from databases like JASPAR, HOCOMOCO, or create your own MEME file:

```text
MEME version 4

ALPHABET= ACGT

MOTIF GATA
letter-probability matrix: alength= 4 w= 5
 0.01  0.01  0.97  0.01
 0.95  0.01  0.01  0.03
 0.05  0.05  0.05  0.85
 0.98  0.01  0.01  0.00
 0.97  0.01  0.01  0.01
```

### Interpreting results (Seqlets)

Seqlets represent **important functional elements** identified by the model. High-attribution seqlets matched to known motifs suggest the model has learned biologically meaningful patterns.

**Example interpretation:**

```python
# Find most significant seqlets
top_seqlets = seqlets.nlargest(5, 'attribution')

for idx, row in top_seqlets.iterrows():
    print(f"\nSeqlet at position {row['start']}-{row['end']}")
    print(f"Attribution: {row['attribution']:.4f}")
    print(f"P-value: {row['p-value']:.2e}")

    if motif_idxs is not None and idx < len(motif_idxs):
        print(f"Matches: Motif {motif_idxs[idx]} (p={motif_pvalues[idx]:.2e})")
```

### Example visualizations

Here are examples of seqlet visualizations showing the top 5 most important sequence patterns discovered by the model:

**Seqlet 1:**
<img src="../../interpretability_plots/seqlet_1.png" width="100%" alt="Seqlet 1 visualization showing attribution pattern">

**Seqlet 2:**
<img src="../../interpretability_plots/seqlet_2.png" width="100%" alt="Seqlet 2 visualization showing attribution pattern">

**Seqlet 3:**
<img src="../../interpretability_plots/seqlet_3.png" width="100%" alt="Seqlet 3 visualization showing attribution pattern">

**Seqlet 4:**
<img src="../../interpretability_plots/seqlet_4.png" width="100%" alt="Seqlet 4 visualization showing attribution pattern">

**Seqlet 5:**
<img src="../../interpretability_plots/seqlet_5.png" width="100%" alt="Seqlet 5 visualization showing attribution pattern">

*Each seqlet visualization shows the attribution pattern as a sequence logo within the identified important region.*

## Running Full Interpretability Pipeline

The `scripts/interpret_model.py` script provides a complete pipeline for running all three analyses with Hydra configuration.

### Basic Usage

For a complete interpretability analysis on a finetuned checkpoint:

```bash
# Use default settings (uses checkpoint path from config)
uv run python scripts/interpret_model.py

# Use quick analysis preset (faster, fewer shuffles)
uv run python scripts/interpret_model.py analysis=interpret/quick

# Override device setting
uv run python scripts/interpret_model.py device=cuda

# Combine multiple overrides
uv run python scripts/interpret_model.py analysis=interpret/quick device=cuda
```

### Analysis Presets

**`standard` (default):**

- 20 shuffles for attribution
- Tests 3 motifs (GATA, E-box, Ets)
- Position-specific testing
- Comprehensive analysis for publication

**`quick`:**

- 5 shuffles for attribution
- Tests 2 motifs
- Skips position testing
- Faster for exploratory work

### Configuration

Default settings are in `conf/analysis/interpret/standard.yaml`:

```yaml
attribution:
  enabled: true
  targets:
    mode: single  # Options: single, list, range, pattern, all
    index: 0      # For mode=single
  species: human
  n_shuffles: 20
  batch_size: 1

marginalization:
  enabled: true
  motifs:
    - GATAA    # GATA factor
    - CACGTG   # E-box
    - CAGCTG   # Ets factor

seqlets:
  enabled: true
  motifs_file: data/test_motifs.meme
```

### Key Overrides

Override any setting via command line:

```bash
# Change device
python scripts/interpret_model.py device=cuda

# Adjust attribution shuffles
python scripts/interpret_model.py analysis.attribution.n_shuffles=10

# Test different motifs
python scripts/interpret_model.py \
    analysis.marginalization.motifs=[GATAA,TACAGT,CAGCTG]

# Change output directory
python scripts/interpret_model.py output_dir=my_analysis_output

# Use specific checkpoint
python scripts/interpret_model.py checkpoint=path/to/model.ckpt
```

### Output

The analysis generates:

- **Attribution visualizations**: Importance tracks and attribution logos
- **Motif effects**: Quantified effects of regulatory motifs (GATA, E-box, Ets)
- **Position analysis**: Motif effects at different sequence positions
- **Seqlet discoveries**: Important sequence patterns matched to known motifs
- **Plots**: Saved to `interpretability_plots/` (or custom `output_dir`)
- **Config**: Saved to `hydraruns/interpret_run/` for reproducibility

## Selecting Targets for Analysis

For multi-output models (e.g., Enformer with 5000+ tracks), you can select which outputs to analyze using flexible target selection strategies.

### Target Selection Modes

#### 1. Single Target (Default)

Analyze one specific track:

```bash
python scripts/interpret_model.py \
    analysis.attribution.targets.mode=single \
    analysis.attribution.targets.index=42
```

#### 2. List of Targets

Analyze specific tracks by index:

```bash
python scripts/interpret_model.py \
    analysis.attribution.targets.mode=list \
    analysis.attribution.targets.indices=[0,5,10,42,100]
```

#### 3. Range of Targets

Analyze a range of consecutive tracks:

```bash
python scripts/interpret_model.py \
    analysis.attribution.targets.mode=range \
    analysis.attribution.targets.start=0 \
    analysis.attribution.targets.end=50 \
    analysis.attribution.targets.step=10
```

#### 4. Pattern Matching

Find and analyze tracks matching description patterns (most flexible!):

```bash
# All K562 DNase tracks
python scripts/interpret_model.py \
    analysis.attribution.targets.mode=pattern \
    'analysis.attribution.targets.patterns=["DNASE:K562"]'

# Multiple patterns (DNase and ChIP-seq for H3K27ac)
python scripts/interpret_model.py \
    analysis.attribution.targets.mode=pattern \
    'analysis.attribution.targets.patterns=["DNASE:K562","CHIP:.*H3K27ac"]'
```

#### 5. All Targets

Analyze all available tracks (use with caution!):

```bash
python scripts/interpret_model.py \
    analysis.attribution.targets.mode=all \
    analysis.attribution.targets.max_targets=100  # Safety limit
```

### Preset Target Configurations

Use curated target sets for common analyses:

```bash
# K562 cell line core epigenetic marks
python scripts/interpret_model.py \
    +analysis/interpret/targets=k562_epigenome

# All DNase hypersensitivity tracks
python scripts/interpret_model.py \
    +analysis/interpret/targets=dnase_all

# CAGE transcription start sites
python scripts/interpret_model.py \
    +analysis/interpret/targets=cage

# First 10 tracks (for quick testing)
python scripts/interpret_model.py \
    +analysis/interpret/targets=test_10
```

Available presets in `conf/analysis/interpret/targets/`:

- `k562_epigenome.yaml` - Core epigenetic marks for K562
- `dnase_all.yaml` - All DNase hypersensitivity tracks
- `cage.yaml` - CAGE transcription measurements
- `test_10.yaml` - First 10 tracks for testing

### Discovering Available Targets

Use the `list_targets.py` utility to search for tracks:

```bash
# Search for K562 tracks
python scripts/list_targets.py --query "K562"

# Find all DNase tracks
python scripts/list_targets.py --query "^DNASE:"

# Find ChIP-seq for H3K27ac
python scripts/list_targets.py --query "CHIP:.*H3K27ac"

# Show first 20 tracks
python scripts/list_targets.py --range 0:20

# Test what a config file would select
python scripts/list_targets.py --test-config conf/analysis/interpret/targets/k562_epigenome.yaml

# Export results to file
python scripts/list_targets.py --query "K562" --export k562_tracks.tsv
```

### Multi-Target Analysis Settings

When analyzing multiple targets, control output behavior:

```yaml
attribution:
  targets:
    mode: list
    indices: [0, 5, 10]

  multi_target:
    save_individual: true        # Save each target separately
    output_subdir: "by_target"   # Subdirectory for results
    aggregate: false             # Compute aggregate statistics
```

Results are saved as:

```text
interpretability_plots/
├── by_target/
│   ├── attributions_target_0.pt
│   ├── attributions_target_5.pt
│   └── attributions_target_10.pt
├── attribution_logo.png        # From first target
└── importance_track.png
```

Each saved file contains:

```python
{
    'attributions': torch.Tensor,  # Attribution scores
    'importance': torch.Tensor,    # Summed importance
    'target_idx': int,             # Target index
    'target_info': dict,           # Metadata (description, etc.)
}
```

### Example Workflows

**Analyze specific cell type:**

```bash
# Find K562 tracks
python scripts/list_targets.py --query "K562" --max-results 20

# Analyze selected K562 tracks
python scripts/interpret_model.py \
    analysis.attribution.targets.mode=pattern \
    'analysis.attribution.targets.patterns=["DNASE:K562","CHIP:K562"]'
```

**Compare across cell types:**

```bash
# Analyze DNase in multiple cell types
python scripts/interpret_model.py \
    analysis.attribution.targets.mode=pattern \
    'analysis.attribution.targets.patterns=["DNASE:K562","DNASE:GM12878","DNASE:HepG2"]'
```

**Quick exploratory analysis:**

```bash
# Test on first 10 tracks
python scripts/interpret_model.py \
    +analysis/interpret/targets=test_10 \
    analysis.attribution.n_shuffles=5
```

## Model Wrappers

### EnformerWrapper

The `EnformerWrapper` class handles model-specific requirements for interpretability:

- **Tensor transposition**: Converts between tangermeme format `(batch, 4, length)` and Enformer format `(batch, length, 4)`
- **Gradient checkpointing**: Disables checkpointing (incompatible with DeepLIFT/SHAP)
- **Device management**: Ensures model and inputs are on the same device

```python
from enhancerdesigner.interpretation import EnformerWrapper

# Wrap your model
wrapped_model = EnformerWrapper(model, config=wrapper_config)

# Now use with interpretability tools
attributions = deep_lift_shap(wrapped_model, X, target=0)
```

### Loading from checkpoint

Use `load_model_from_checkpoint` to load and wrap a model in one step:

```python
from enhancerdesigner.interpretation import load_model_from_checkpoint

model = load_model_from_checkpoint(
    checkpoint_path="model.ckpt",
    model_config=cfg.model,
    device="cuda"
)
```

## Best Practices

### Memory Management

1. **Use batch_size=1** for large models to avoid OOM errors
2. **Clear GPU cache** before analysis: `torch.cuda.empty_cache()`
3. **Process sequences individually** rather than in large batches
4. **Reduce n_shuffles** if hitting memory limits (try 5-10 instead of 20)

### Choosing Parameters

**n_shuffles for attribution:**

- Testing: 5-10 (faster, less robust)
- Production: 20-30 (slower, more robust)
- Publication: 50+ (slowest, most robust)

**target for multi-track models:**

- Specify the output track index you're interested in
- For genome-wide models with 1000+ tracks, analyze specific tracks individually
- Use `target=None` only for single-output models

### Reproducibility

Always set random seeds:

```python
import torch
import random
import numpy as np

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# Then use random_state in function calls
attributions = deep_lift_shap(model, X, random_state=seed)
```

### Validation

Cross-check computational predictions with:

- **Known biology**: Do attributions highlight known regulatory motifs?
- **Experimental data**: Do predicted effects match mutagenesis experiments?
- **Multiple methods**: Compare attribution analysis with marginalization results
- **Independent sequences**: Test on held-out sequences to ensure generalization

## Common Pitfalls

1. **Tensor shape mismatches**: Check dimension order (`(batch, 4, length)` vs `(batch, length, 4)`)
2. **OOM errors**: Reduce batch size, reduce n_shuffles, or use CPU
3. **Gradient checkpointing**: Must be disabled for DeepLIFT/SHAP (EnformerWrapper handles this)
4. **Device mismatches**: Ensure model and data are on the same device
5. **Seqlets empty results**: Can happen with low-attribution sequences or edge cases in the algorithm

## References

- **tangermeme**: [https://github.com/jmschrei/tangermeme](https://github.com/jmschrei/tangermeme)
- **DeepLIFT paper**: Shrikumar et al., 2017, ICML
- **SHAP**: Lundberg & Lee, 2017, NeurIPS
- **TF-MoDISco** (seqlets): Shrikumar et al., 2018, bioRxiv

## Command-Line Interface

All interpretation methods can be run via `inference.py` without writing Python code.

**Note:** `inference.py` accepts sequences from a TSV/CSV file or a FASTA file.

TSV/CSV format (default, `data.file_path=sequences.tsv`):

```text
sequence
ACGTACGTACGTACGTACGTACGT...
TTGGTTGGTTGGTTGGTTGGTTGG...
```

FASTA format (`data=inference/fasta data.file_path=sequences.fa`):

```text
>seq1
ACGTACGTACGTACGTACGTACGT...
>seq2
TTGGTTGGTTGGTTGGTTGGTTGG...
```

### Attribution analysis

```bash
# Gradient-based contributions (fast, model-agnostic)
uv run python enhancerdesigner/inference.py \
  data.file_path=sequences.tsv \
  task=contributions \
  contributions.backend=gradient \
  contributions.method=saliency_map \
  contributions.target_idx=0 \
  contributions.n_sequences=10

# Tangermeme-based contributions (robust, Enformer-optimized)
uv run python enhancerdesigner/inference.py \
  data.file_path=sequences.tsv \
  task=contributions \
  contributions.backend=tangermeme \
  contributions.target_idx=0 \
  contributions.n_shuffles=20 \
  contributions.n_sequences=5
```

### Seqlet discovery

```bash
uv run python enhancerdesigner/inference.py \
  data.file_path=sequences.tsv \
  task=seqlets \
  seqlets.target_idx=0 \
  seqlets.n_shuffles=20 \
  seqlets.motifs_file=data/jaspar_motifs.meme \
  seqlets.plot_top_n=10
```

### Genomic region visualization

```bash
# Requires TSV with columns: sequence, chromosome, start, end
uv run python enhancerdesigner/inference.py \
  data.file_path=genomic_regions.tsv \
  task=genomic_region \
  genomic_region.target_idx=0 \
  genomic_region.fasta_file=genome.fa \
  genomic_region.bigwig_file=experiment.bw \
  genomic_region.gtf_file=genes.gtf \
  genomic_region.enhancer_file=enhancers.tsv \
  genomic_region.phylop_file=phylop.bw
```

### Configuration files

All parameters can be set in YAML config files. See `conf/config_inference.yaml` for full options.

**Key differences from programmatic API:**

- `inference.py` supports both gradient and tangermeme backends for contributions
- Automatically handles data loading from TSV/CSV files and FASTA files (use `data=inference/fasta`)
- Saves outputs to organized directories with Hydra
- Each task requires a separate invocation: run `task=contributions`, then `task=seqlets`, then `task=genomic_region`

## Additional Resources

- Example scripts: `scripts/interpret_model.py`
- Configuration: `conf/config_interpret.yaml`, `conf/analysis/interpret/standard.yaml`
- Model wrappers: `enhancerdesigner/interpretation/tangermeme/wrappers.py`
- Attribution implementation: `enhancerdesigner/interpretation/tangermeme/attribution.py`
- Marginalization implementation: `enhancerdesigner/interpretation/tangermeme/marginalization.py`
- Seqlets implementation: `enhancerdesigner/interpretation/tangermeme/seqlets.py`
