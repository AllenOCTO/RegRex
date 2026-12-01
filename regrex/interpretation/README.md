# Interpretability Analyses

This module provides interpretability tools for analyzing RegRex models, built on top of [tangermeme](https://github.com/jmschrei/tangermeme). These methods help you understand what your model has learned and which sequence features drive predictions.

## Overview

The interpretability module supports three main types of analysis:

1. **Attribution Analysis** - Identify which nucleotides are important for predictions
2. **Marginalization Analysis** - Test the effect of specific motifs on predictions
3. **Seqlets Analysis** - Discover and annotate important sequence patterns

## Choosing the Right Tool

Interpretation and embedding extraction use separate entrypoints, with method presets in `conf/method/`.

Both entrypoints select `method=<preset>` with flat `method.<parameter>`
settings. `cfg.method.name` identifies the runner kind, not the preset filename;
custom presets can reuse a known runner. Contributions and seqlets use
`method.algorithm` to select their inner algorithm.

When extending `config_interpret`, select the method through `defaults`, not by
setting only `method.name`:

```yaml
defaults:
  - config_interpret
  - override method: seqlets
  - _self_

method:
  n_shuffles: 20
```

Standalone configs use a flat `method:` mapping with an explicit `name:` and
parameters supported by that runner. See the
[configuration guide](../../docs/guides/inference.md#method-configuration).

### 1. `interpret.py` - Interpretation methods

Best for:

- Quick exploratory analysis
- Well-defined sequences from a CSV/TSV file
- Running contributions, seqlets, saturation mutagenesis, marginalization, or genomic region visualization

```bash
# First, prepare a TSV/CSV file with sequences (e.g., sequences.tsv with "sequence" column)
# Example format:
#   sequence
#   ACGTACGTACGT...
#   TTGGTTGGTTGG...

# Compute contributions with gradient-based methods (fast, works for any model)
uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=contributions \
  method.backend=gradient \
  method.algorithm=saliency

# Or use tangermeme backend (more robust for Enformer, requires more compute)
uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=contributions \
  method.backend=tangermeme \
  method.n_shuffles=20

# Discover sequence patterns
uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=seqlets \
  method.motifs_file=data/motifs.meme

# Visualize genomic regions with annotations (requires chrom, start, end columns)
uv run regrex-interpret \
  data.file_path=regions.tsv \
  method=genomic_region \
  method.gtf_file=genes.gtf \
  method.bigwig_file=experiment.bw
```

### 2. `inference.py` - Embedding extraction

`conf/config_inference.yaml` selects `method: embeddings` from `conf/method/embeddings.yaml`.
UMAP is enabled by default; t-SNE and PCA can be enabled independently.

```bash
uv run regrex-inference \
  data.file_path=sequences.tsv \
  method=embeddings \
  method.pca.enabled=true
```

### Attribution method comparison

| Method | Backend | Speed | Memory | Best For |
|--------|---------|-------|--------|----------|
| `saliency` | gradient | Fast | Low | Quick exploration, debugging |
| `integrated_gradients` | gradient | Medium | Medium | Scores add up to the prediction change; check the completeness residual |
| `ism` | gradient | Slow (one forward pass per substitution) | Low | Exact effect of every single-base change |
| `deep_lift_shap` | tangermeme | Slow | High | Most robust, publication quality |

### Interpretation and Inference Pipeline Architecture

The interpretation and inference entrypoints share data loading and method runners:

```text
┌─────────────────────────────────────────────────────────────┐
│             interpret.py / inference.py main()               │
│  1. Load model → 2. Load data → 3. Run method → 4. Save     │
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

**Method-specific workflows:**

**Contributions method:**

```text
Sequences → One-hot encode → Attribution backend → Attributions (N, L, 4)
                                     │
                     ┌───────────────┴───────────────┐
                     ▼                               ▼
              Gradient Backend              Tangermeme Backend
              (saliency,                    (deep_lift_shap with
               integrated_gradients, ism)    shuffled references)
```

**Seqlets method:**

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
# Run methods in separate invocations — one method per run
uv run regrex-inference \
  data.file_path=sequences.tsv \
  method=embeddings

uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=contributions

uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=seqlets

# Use synthetic data for testing
uv run regrex-interpret \
  data=inference/synthetic \
  data.n_sequences=10 \
  method=contributions

# Load from zarr genome dataset
uv run regrex-inference \
  data=inference/zarr \
  data.zarr_root=/path/to/dataset.zarr \
  data.test_chroms=[chr1,chr3] \
  method=embeddings

# Load from a FASTA file
uv run regrex-inference \
  data=inference/fasta \
  data.file_path=sequences.fa \
  method=embeddings
```

### Output Structure

```text
outputs/YYYY-MM-DD/HH-MM-SS/inference/
  ├── embeddings.npz              # (N, embedding_dim) array + metadata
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

### Input requirements

`deep_lift_shap` and `marginalize` take any `BaseModel` and reach it through its
differentiable `forward_onehot` path; `TangermemeWrapper` does the layout conversion,
species selection and output reduction tangermeme needs, so you do not wrap the model
yourself. Sequences are one-hot in tangermeme's channels-first layout `(B, 4, L)` in the
canonical encoding from `regrex.utils.sequence_encoding`:

- **A/C/G/T and N are accepted.** N stays all-zero, is never shuffled into references, and
  scores zero, as in the native gradient methods.
- **Padding is accepted.** tangermeme itself cannot represent the padding row, so the adapter
  hands it a placeholder base and `TangermemeWrapper` restores the canonical row before the
  model runs. Padding is never shuffled into references and scores zero. Fill is identified
  by `content_mask`, never by nucleotide value, so pass the mask for mask-aware models.
- **Completeness is checked.** DeepLIFT is exact only for operations tangermeme's rescale rule
  covers; nonlinear leaf modules outside that set (for example enformer-pytorch's own `GELU`)
  are named in a warning before the run, and functional nonlinearities cannot be seen at all.
  After the run the completeness residual of every sequence, how far its attributions sum
  from the prediction difference they explain, is logged (`completeness="report"`, the
  default). `completeness="strict"` raises when a residual exceeds `completeness_tolerance`;
  `completeness="off"` skips the extra forward passes. In inference, set
  `method.completeness` for `contributions` (tangermeme backend), `seqlets` and
  `genomic_region`. A small residual is a diagnostic, not proof that every operation has a
  valid rule. In particular, the residual is relative only when the prediction difference is
  at least 1; below that it is the absolute gap, which is small whenever the model's output is
  small, so such a model passes however incomplete its attributions are. The log therefore also
  gives the gap relative to the size of the attributions, which does not depend on the output
  scale, and a warning is logged, without raising, when that exceeds the tolerance although
  the residual passed. Treat that warning as "completeness could not be confirmed". A residual
  that is not finite means a prediction or an attribution was NaN or infinite, so the scores of
  that sequence are unusable: `"report"` logs a warning that names the affected sequences and
  `"strict"` raises.
- **`content_mask`** `(B, L)` is optional. Mask-aware models receive it with every evaluated
  row, and positions it marks as fill are held fixed in the references and score zero. A plain
  `nn.Module` cannot be handed the mask, but its fill positions are held fixed and score zero
  all the same.

### Example usage

```python
from regrex.interpretation import deep_lift_shap, load_model_for_tangermeme
from regrex.utils.sequence_encoding import seq_to_one_hot_torch

# Load model (any BaseModel works; this helper also loads from a checkpoint)
model = load_model_for_tangermeme('model.ckpt', model_config)

# Prepare sequence (batch, 4, length); every position a base or N
sequence = "ATCG..." * 50000
X = seq_to_one_hot_torch(sequence).unsqueeze(0)

# Compute attributions
attributions = deep_lift_shap(
    model=model,
    X=X,
    target=0,  # Track index to explain; None sums all tracks of the species
    n_shuffles=20,  # More shuffles = more robust, but slower
    batch_size=1,
    random_state=42,
    device="cuda",
    species="human",  # Multi-species models only; single-species models ignore it
)

# Find most important positions
importance = attributions.abs().sum(dim=1)  # Sum across nucleotides
top_positions = importance.topk(10).indices
```

### Key parameters

- **`target`**: Track index to explain, validated against the model's tracks for the selected species. `None` explains the sum over all tracks.
- **`species`**: Species head for multi-species models (default `"human"`); single-species models ignore it.
- **`content_mask`**: Optional `(B, L)` boolean mask, True for biological content. See *Input requirements*.
- **`n_shuffles`**: Number of background sequences to generate. More shuffles give more stable results but increase runtime. Typical values: 10-20.
- **`batch_size`**: Number of sequence-reference pairs per forward pass. Use 1 for large models to avoid OOM errors.
- **`random_state`**: Random seed for reproducibility. `None` draws a seed from the global torch RNG
  and logs it. Row `b` shuffles its references with `random_state + b`; the `contributions` and
  `genomic_region` tasks do the same for sequence or region `b`, so their scores match one batched call.

### Interpreting results

The output is float32 with shape `(batch, 4, length)`, attribution scores for each nucleotide (zero at N and masked fill):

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

- **Memory**: Attribution analysis requires backpropagation through the entire model. For large models like Enformer, use `batch_size=1`. Gradient checkpointing must be off while attributions are computed; `deep_lift_shap` switches it off for the run and restores the model's setting afterwards.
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

1. Takes your input sequences and a motif (e.g., "GATAA"; N is a wildcard that keeps the sequence's own base)
2. Substitutes the motif at one position: `start`, or centred on the sequence midpoint when `start=None`
3. Runs the model on both original and modified sequences
4. Returns predictions before and after substitution, each `(B, output_bins, C)` for the selected species
5. You compute the effect as the difference in predictions

Sequences follow the same *Input requirements* as attribution: bases, N or padding in the
canonical encoding; N and padding reach the model as encoded.

### Example usage (Marginalization)

```python
from regrex.interpretation import marginalize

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

- **`motif`**: Either a string over A/C/G/T/N (N keeps the sequence's own base at that column) or a one-hot tensor of shape `(4, motif_length)` or `(B, 4, motif_length)`. Other IUPAC codes are rejected.
- **`start`**: Start position of the substitution. If `None`, the motif is centred on the sequence midpoint. A start that places the motif outside the sequence raises `ValueError`.
- **`species`**: Species head for multi-species models (default `"human"`).
- **`content_mask`**: Optional `(B, L)` boolean mask handed to mask-aware models; a warning is logged when the motif window overlaps masked fill.
- **`batch_size`**: Number of sequences to process at once.

### Interpreting results (Marginalization)

Returns `(y_before, y_after)`, each of shape `(B, output_bins, C)` on the CPU, where:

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
from regrex.interpretation import analyze_seqlets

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

## Configuring Interpretation Methods

`conf/config_interpret.yaml` selects one method per invocation, defaulting to `contributions`.
The available presets are `contributions`, `seqlets`, `saturation_mutagenesis`,
`marginalization`, and `genomic_region`. Their settings live in `conf/method/`.
Genomic visualization settings belong under `method.visualization`.

```bash
# Adjust attribution shuffles
uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=contributions \
  method.backend=tangermeme \
  method.n_shuffles=10

# Test different motifs
uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=marginalization \
  'method.motifs=[GATAA,TACAGT,CAGCTG]'

# Synthetic-sequence example with custom motifs and positions
uv run regrex-interpret --config-name=example_marginalization
```

The marginalization example composes the same method preset and overrides only its
example-specific settings. Outputs and the resolved configuration are written to
the Hydra run directory; override `hydra.run.dir` to choose another location.

## Selecting Targets for Analysis

For multi-output models (e.g., Enformer with 5000+ tracks), you can select which outputs to analyze using flexible target selection strategies.

For contributions, set `method.targets` to a track index, a list of indices,
`all` (use cautiously for models with many outputs), a track name, or a
case-insensitive regular expression searched in the model's track names for the
species the rows are predicted with (root `species` or `data.species_column`). Each
selected track is explained separately.

```bash
# Analyze specific tracks
uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=contributions \
  'method.targets=[0,5,10]'

# Explain every track whose name matches (Enformer names use _ for spaces and colons)
uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=contributions \
  'method.targets=DNASE_K562'
```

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

# Export results to file
python scripts/list_targets.py --query "K562" --export k562_tracks.tsv
```

### Multi-Target Analysis Settings

When analyzing multiple targets, control output behavior:

```yaml
defaults:
  - config_interpret
  - override method: contributions
  - _self_

method:
  targets: [0, 5, 10]
  multi_target:
    save_individual: true        # Save each target separately
    output_subdir: "by_target"   # Subdirectory for results
    aggregate: false             # Compute aggregate statistics
```

## Model Wrappers

### TangermemeWrapper

`TangermemeWrapper` is the single wrapper that presents a model to tangermeme. `deep_lift_shap`
and `marginalize` construct it for you; you only build one yourself to pre-configure a model,
for example through `load_model_for_tangermeme` with `requires_wrapper: true`.

- **Layout and forward path**: tangermeme supplies `(batch, 4, length)`; a `BaseModel` is reached
  through `forward_onehot` on channels-last `(batch, length, 4)`, with the species head selected.
  A `BaseLightningModule` loaded from a training checkpoint is unwrapped to the `BaseModel` it
  trains. Plain modules receive the tensor transposed when `transpose_input` is set.
- **Hooks**: the model is a real child module, so tangermeme's DeepLIFT rescale-rule hooks reach its
  nonlinear layers and completeness holds. tangermeme keeps one activation pair per module, so a
  stateless module registered in several places (Borzoi's trunk `MaxPool1d`) gets its own copy in
  each extra slot for the run, through `shared_modules_separated`, and the originals are put back.
  One registration called more than once per forward pass, such as a single `self.relu` used after
  two layers, cannot be separated. Every forward pass of the run is checked, so reuse that depends
  on the input (a branch on batch size, say) is caught too, and the second call is rejected with an
  error that names the module; give each call its own module. A subclass of a rescale-rule module, such as `class MyReLU(nn.ReLU)`, is also rejected:
  tangermeme hooks it but has no rule for it; use the parent class. tangermeme's hook handles and saved activations are removed after every run, and
  attributes of the same names that you keep on the model (`handles`, `input`, `output`) are left
  as they were.
- **Model mode**: the wrapper reports its model's `training` flag rather than a fresh module's
  default; attribution evaluates the model, and its probe of an unnamed head runs in evaluation
  mode, in the model's dtype, without touching BatchNorm statistics.
- **Gradient checkpointing**: incompatible with DeepLIFT/SHAP. `deep_lift_shap` switches it off on
  the model only for its run, through `gradient_checkpointing_disabled`, and restores the previous
  setting afterwards, so a model reused for training keeps its memory setting. The setting is
  restored as the model's `gradient_checkpointing_state()` recorded it, so AlphaGenome's encoder,
  tower and decoder each keep their own flag. A fine-tuning adapter (`BorzoiAdapter`, for example)
  passes the switch and its restoration on to the backbone it wraps. A wrapper you build
  yourself with `disable_checkpointing` set (the default) disables it permanently at construction;
  passing that wrapper to `deep_lift_shap` or `marginalize` does not disable it again, so a setting
  you re-enabled afterwards is kept.
- **Output reduction**: `sum_bins` gives tangermeme the `(batch, tracks)` it needs for its
  convergence check; `sum_tracks` explains the whole output.

```python
from omegaconf import OmegaConf
from regrex.interpretation import TangermemeWrapper, deep_lift_shap

wrapped_model = TangermemeWrapper(model, OmegaConf.create({"disable_checkpointing": True}))

# Pass either the model or the wrapper; species and target are validated on the model.
attributions = deep_lift_shap(wrapped_model, X, target=0)
```

### Loading from checkpoint

Use `load_model_for_tangermeme` to load and wrap a model in one step:

```python
from regrex.interpretation import load_model_for_tangermeme

model = load_model_for_tangermeme(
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
3. **Gradient checkpointing**: Must be off for DeepLIFT/SHAP; `deep_lift_shap` disables it for the run and restores it
4. **Padded sequences**: accepted and held fixed; pass `content_mask` so mask-aware models treat fill as fill
5. **Device mismatches**: Ensure model and data are on the same device
6. **Seqlets empty results**: Can happen with low-attribution sequences or edge cases in the algorithm

## References

- **tangermeme**: [https://github.com/jmschrei/tangermeme](https://github.com/jmschrei/tangermeme)
- **DeepLIFT paper**: Shrikumar et al., 2017, ICML
- **SHAP**: Lundberg & Lee, 2017, NeurIPS
- **TF-MoDISco** (seqlets): Shrikumar et al., 2018, bioRxiv

## Command-Line Interface

All interpretation methods can be run via `interpret.py` without writing Python code.

**Note:** `interpret.py` accepts sequences from a TSV/CSV file or a FASTA file.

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
uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=contributions \
  method.backend=gradient \
  method.algorithm=saliency \
  method.target_idx=0 \
  method.n_sequences=10

# Tangermeme-based contributions (robust, Enformer-optimized)
uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=contributions \
  method.backend=tangermeme \
  method.target_idx=0 \
  method.n_shuffles=20 \
  method.n_sequences=5
```

### Seqlet discovery

```bash
uv run regrex-interpret \
  data.file_path=sequences.tsv \
  method=seqlets \
  method.target_idx=0 \
  method.n_shuffles=20 \
  method.motifs_file=data/jaspar_motifs.meme \
  method.plot_top_n=10
```

### Genomic region visualization

```bash
# Requires TSV with columns: sequence, chrom, start, end
uv run regrex-interpret \
  data.file_path=genomic_regions.tsv \
  method=genomic_region \
  method.target_track=0 \
  method.fasta_file=genome.fa \
  method.bigwig_file=experiment.bw \
  method.gtf_file=genes.gtf \
  method.enhancer_file=enhancers.tsv \
  method.phylop_file=phylop.bw
```

### Configuration files

All parameters can be set in YAML config files. See `conf/config_interpret.yaml` and `conf/method/` for interpretation options,
or `conf/config_inference.yaml` and `conf/method/embeddings.yaml` for embeddings.

**Key differences from programmatic API:**

- `interpret.py` supports both gradient and tangermeme backends for contributions
- Automatically handles data loading from TSV/CSV files and FASTA files (use `data=inference/fasta`)
- Saves outputs to organized directories with Hydra
- Each method requires a separate invocation: run `method=contributions`, then `method=seqlets`, then `method=genomic_region`

## Additional Resources

- Entrypoints: `regrex/interpret.py`, `regrex/inference.py`
- Configuration: `conf/config_interpret.yaml`, `conf/config_inference.yaml`, `conf/method/`
- Model wrappers: `regrex/interpretation/tangermeme/wrappers.py`
- Attribution implementation: `regrex/interpretation/tangermeme/attribution.py`
- Marginalization implementation: `regrex/interpretation/tangermeme/marginalization.py`
- Seqlets implementation: `regrex/interpretation/tangermeme/seqlets.py`
