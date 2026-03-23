# enhancer designer

![Tests](badges/tests.svg)  ![Coverage](badges/coverage.svg) [![Pre-commit checks](https://github.com/AllenOCTO/enhancer-designer/actions/workflows/style_and_format_checks.yaml/badge.svg)](https://github.com/AllenOCTO/enhancer-designer/actions/workflows/style_and_format_checks.yaml)

Codebase for designing enhancer sequences and continuously improving models through experimental validation using a lab-in-the-loop approach.

## Installing the environment

> [!NOTE]
> Requires `uv` package manager. Install from [uv documentation](https://docs.astral.sh/uv/).

**Quick install on Unix:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Clone repository:**

```bash
git clone git@github.com:AllenOCTO/enhancer-designer.git
# or with https
# git clone https://github.com/AllenOCTO/enhancer-designer.git
cd enhancer-designer
```

### Install dependencies

**Basic installation (core dependencies only):**

```bash
uv sync
```

**With development tools:**

```bash
uv sync --group dev
```

**With Jupyter notebook support:**

```bash
uv sync --group notebooks
```

**With both dev and notebooks:**

```bash
uv sync --group dev --group notebooks
# Shorthand (installs all groups except flash-attn):
uv sync --all-groups --no-group flash-attn
```

> [!IMPORTANT]
> Only use `--all-groups` with the `-no-group flash-attn` flag at this stage. Simple `--all-groups` will try to build `flash-attn` with build isolation, which will fail. See the flash-attn section below if you need it.

### Optional: Installing flash-attn for Borzoi

If you want to use `borzoi-pytorch` with flash attention support, you'll need to install `flash-attn`. This requires special handling due to build dependencies.

> [!WARNING]
> Flash-attn has complex build requirements and needs PyTorch to be installed first. Follow these steps exactly:

**Step 1:** Install all dependencies except flash-attn:

```bash
uv sync --no-group flash-attn
```

**Step 2:** Install flash-attn without build isolation (so it can find PyTorch):

```bash
uv sync --all-groups --no-build-isolation
```

> [!TIP]
> The `--no-build-isolation` flag allows flash-attn to use the already-installed PyTorch during its build process.

### Verify installation

```bash
# Test basic imports
uv run python -c "import torch; import enhancerdesigner; print('✓ Installation successful')"

# If you installed notebooks group:
uv run ipython --version
```

## Development

### Pre-commit hooks

Pre-commit hooks automatically format code and run checks before commits to keep the codebase clean.

**Setup:**

```bash
uv sync --group dev
uv run pre-commit install
```

> [!NOTE]
> Hooks run automatically on commit and use the ruff configuration from `pyproject.toml`.

**What gets checked:**

- **Ruff** - Code formatting and linting with auto-fix
- **File hygiene** - Trailing whitespace, end-of-file fixers, YAML validation
- **Lock file sync** - Ensures `uv.lock` matches `pyproject.toml`
- **Markdown linting** - Consistent markdown formatting

**Manual commands:**

```bash
# Run on all files
uv run pre-commit run --all-files

# Run on specific files
uv run pre-commit run --files path/to/file.py

# Update hook versions
uv run pre-commit autoupdate
```

> [!TIP]
> Mypy type checking is run as a workflow in CI, but you can also run it locally with `uv run mypy .` in case there are type errors that pre-commit doesn't catch.

## Preparing the data

Prepare ML-ready zarr datasets from raw genomic data.

**Required inputs:**

- Fasta files (genome sequences)
- BED files (genomic regions of interest)
- BigWig files (signal tracks)

**Instructions:**

- [Single-species datasets](./docs/data_prep/single-species.md)
- [Multi-species datasets](./docs/data_prep/multi-species.md)

## Training a model

### Available Models

The repository supports two model architectures:

- **Enformer** (default): Transformer-based model for genomic sequence prediction
- **DilatedCNN**: Dilated convolutional neural network for efficient sequence modeling

### Quick Start

Quick test with the toy dataset (Enformer):

```bash
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    trainer.max_epochs=5 \
    scheduler=linear_warmup_linear_decay \
    name=single-species_fast_test
```

Train with DilatedCNN:

```bash
uv run python enhancerdesigner/train.py \
    model=dilated_cnn \
    data=single_species_toy \
    trainer.max_epochs=5 \
    scheduler=linear_warmup_linear_decay \
    name=dilated-cnn_test
```

`lightning` automatically selects available GPUs. To specify the number of GPUs use the `trainer.devices=N` overwrite.

## Fine-tuning a pretrained model

The repository includes a dedicated finetuning module that adapts pretrained Enformer models to your custom datasets. This is faster and often more effective than training from scratch, especially with limited data.

### Basic usage

```bash
uv run python enhancerdesigner/finetune.py \
    data=your_data_config \
    trainer.max_epochs=10 \
    name=finetuned_enformer
```

### Key configuration options

The finetuning module provides several important parameters (defined in `conf/model/finetune.yaml`):

- **`model.pretrained_model_name`**: HuggingFace model identifier (default: `EleutherAI/enformer-official-rough`)
- **`model.freeze_n_layers`**: Number of transformer layers to freeze from the beginning. Set to `0` to train all layers, or e.g. `2` to freeze all but the last 2 layers (default: `2`)
- **`model.use_checkpointing`**: Enable gradient checkpointing to reduce memory usage (default: `true`)
- **`model.post_transformer_embed`**: Use embeddings directly after the transformer block instead of after final pointwise layers (default: `false`)
- **`learning_rate`**: Learning rate for finetuning (default: `1e-4`, lower than the `3e-4` used for training from scratch)

### Example: Fine-tune with custom settings

```bash
uv run python enhancerdesigner/finetune.py \
    data=your_data_config \
    model.pretrained_model_name=EleutherAI/enformer-official-rough \
    model.freeze_n_layers=4 \
    learning_rate=5e-5 \
    trainer.max_epochs=15 \
    trainer.devices=2 \
    name=custom_finetuned_model
```

### Training on Beaker

Example Beaker experiment configs are in `beaker/experiments/`. Notes on which beaker image to use or how to special one are in `beaker/image/README.md`.

To run training on Beaker, you’ll need to clone the repository inside the container. A read-only token for the repo is stored as the `ED_GITHUB_TOKEN` secret in the `ai2/EnhancerDesigner` workspace.

Read it using the CLI:

```bash
beaker secret read ED_GITHUB_TOKEN --workspace ai2/EnhancerDesigner
```

Or set it in your experiment YAML:

```yaml
envVars:
  - name: GITHUB_TOKEN
    secret: ED_GITHUB_TOKEN
```

Inside the container, access it via `os.environ` in Python or `$GITHUB_TOKEN` in bash.
For example, to clone the repository:

```bash
git clone "https://${GITHUB_TOKEN}@github.com/AllenOCTO/enhancer-designer.git" /work/enhancer-designer
```

More details on Beaker secrets: [concept/secrets @ Beaker docs](https://beaker-docs.apps.allenai.org/concept/secrets.html)

The code also uses wandb for experiment tracking.
Set the `WANDB_API_KEY` secret in the workspace if you want to log runs.
You can force re-login before training:

```bash
uv run wandb login --relogin ${WANDB_API_KEY}
```

## Interpretability

Tools for interpreting enhancer-designer models using [tangermeme](https://github.com/jmschrei/tangermeme).

### DeepLIFT/SHAP Attribution

Compute importance scores for each nucleotide:

```python
from enhancerdesigner.interpretation import deep_lift_shap
from enhancerdesigner.models import EnformerLightningModule

# Load your model
model = EnformerLightningModule.load_from_checkpoint('path/to/checkpoint.ckpt')

# Load sequences (shape: batch, 4, length)
# X should be one-hot encoded sequences

# Compute DeepLIFT attributions for output index 0
attributions = deep_lift_shap(model, X, target=0, random_state=42)

# attributions has shape (batch, 4, length)
# Positive values = nucleotides that increase the prediction
```

### Motif Marginalization

Marginalization reveals what sequence features a model has learned by substituting motifs into background sequences and measuring the effect on predictions. The approach "marginalizes" over the background sequence to isolate the marginal effect of a specific motif without confounding interactions. This is useful for testing known transcription factor binding sites to determine which are relevant for model predictions.

The `marginalize` function makes predictions on background sequences both before and after substituting in a motif, returning both sets of predictions. You can then compare them (e.g., by taking differences or Euclidean distances) to quantify the motif's effect.

Test the effect of adding a motif to sequences:

```python
from enhancerdesigner.interpretation import marginalize

# Test GATA motif effect
y_before, y_after = marginalize(model, X, "GATAA")

# Compute effect size (average across batch and positions)
effect = (y_after - y_before).mean(dim=(0, 1))

# Test motif at specific position
y_before, y_after = marginalize(model, X, "GATAA", start=5000)
```

### Finding Important Regions

```python
# Compute attributions
attr = deep_lift_shap(model, X, target=0)

# Sum importance across nucleotides
importance = attr.abs().sum(dim=1)  # (batch, length)

# Find top 10 most important positions per sequence
top_positions = importance.topk(10, dim=1)
```

### Testing Multiple Motifs

```python
motifs = ["GATAA", "CACGTG", "CAGCTG"]  # GATA, E-box, Ets

effects = {}
for motif in motifs:
    y_before, y_after = marginalize(model, X, motif)
    effects[motif] = (y_after - y_before).mean()
    
# Find most effective motif
best_motif = max(effects, key=effects.get)
print(f"Strongest effect: {best_motif} ({effects[best_motif]:.3f})")
```

### Choosing the Right Tool

The enhancerdesigner package provides two interfaces for interpretation:

**1. `inference.py` - Streamlined analysis for single sequences or small batches**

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
  tasks=[contributions] \
  contributions.backend=gradient \
  contributions.method=saliency_map

# Or use tangermeme backend (more robust for Enformer, requires more compute)
uv run python enhancerdesigner/inference.py \
  data.file_path=sequences.tsv \
  tasks=[contributions] \
  contributions.backend=tangermeme \
  contributions.n_shuffles=20

# Discover sequence patterns
uv run python enhancerdesigner/inference.py \
  data.file_path=sequences.tsv \
  tasks=[seqlets] \
  seqlets.motifs_file=data/motifs.meme

# Visualize genomic regions with annotations (requires chromosome, start, end columns)
uv run python enhancerdesigner/inference.py \
  data.file_path=regions.tsv \
  tasks=[genomic_region] \
  genomic_region.gtf_file=genes.gtf \
  genomic_region.bigwig_file=experiment.bw
```

**2. `scripts/interpret_model.py` - Comprehensive batch analysis**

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

**Comparison table:**

| Feature | `inference.py` | `scripts/interpret_model.py` |
|---------|---------------|------------------------------|
| Input format | TSV/CSV sequences | FASTA or Hydra config |
| Attribution backends | Gradient + Tangermeme | Tangermeme only |
| Seqlets discovery | ✓ | ✓ |
| Motif marginalization | ✗ | ✓ |
| Genomic region viz | ✓ | ✓ (more options) |
| Multi-target batching | Single task per run | Multiple targets in one run |
| Best for | Quick analysis, exploration | Research workflows, batch processing |

**Attribution method comparison:**

| Method | Backend | Speed | Memory | Best For |
|--------|---------|-------|--------|----------|
| `saliency_map` | gradient | Fast | Low | Quick exploration, debugging |
| `integrated_grad` | gradient | Medium | Medium | More accurate than saliency |
| `deep_lift_shap` | tangermeme | Slow | High | Most robust, publication quality |

See [enhancerdesigner/interpretation/README.md](enhancerdesigner/interpretation/README.md) for detailed usage examples.

### Running a Complete Analysis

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

The script is configured using Hydra with the following configurable options:

**Analysis presets:**
- `standard` (default): 20 shuffles for attribution, tests 3 motifs, position-specific testing
- `quick`: 5 shuffles for attribution, tests 2 motifs, skips position testing (faster)

**Key overrides:**
- `device=cpu` or `device=cuda`: Device to run analysis on
- `analysis.attribution.n_shuffles=N`: Number of background shuffles
- `analysis.marginalization.motifs=[MOTIF1,MOTIF2,...]`: Motifs to test
- `output_dir=path`: Where to save plots (default: `interpretability_plots/`)

Output:
- Computes DeepLIFT/SHAP attributions and identifies important positions
- Creates visualization plots (attribution logos, importance tracks)
- Tests multiple regulatory motifs (GATA, E-box, Ets)
- Evaluates motif effects at different positions
- Saves plots to `interpretability_plots/` and config to `hydraruns/interpret_run/`

## Tutorials

> [!NOTE]
> Tutorials are in development. They live in the `tutorials/` directory as Python scripts and are converted to Jupyter notebooks with [jupytext](https://jupytext.readthedocs.io/).
> Requires the `notebooks` dependency group: `uv sync --group notebooks`.

Tutorials are authored as `.py` scripts to simplify reviewing diffs in git. To convert a script to a notebook:

```bash
uv run jupytext --to notebook tutorials/dilated_cnn_inference.py
```

Changes made directly in a `.ipynb` can be synced back to the script:

```bash
uv run jupytext --to py:percent tutorials/dilated_cnn_inference.ipynb
```

## Generating sequences

Design synthetic regulatory sequences using [Ledidi](https://github.com/jmschrei/ledidi) gradient-based optimization with a pretrained Enformer model as the oracle.

### Quick start

Design a 256 bp sequence that maximizes DNASE accessibility in HepG2 while minimizing it in HCT116, using the example config:

```bash
uv run python enhancerdesigner/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    name=example_generation
```

### How it works

1. A random 256 bp DNA sequence is generated (configurable via `data=generate/random`).
2. The sequence is padded to Enformer's 196 608 bp input length and fed through the pretrained model.
3. Ledidi optimizes the sequence to push selected track predictions toward target values (high = 4.0, low = 0.0 in the example).
4. Designed sequences and optimization history are saved under `hydraruns/<name>/`.

### Choosing target tracks

The example config (`conf/generator/ledidi_example.yaml`) targets two DNASE tracks. Override `track_targets` on the command line to design for any of Enformer's 5 313 human output tracks:

```bash
uv run python enhancerdesigner/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    "++generator.target_config.track_targets={DNASE\:K562__ENCFF413AHU: 4.0, DNASE\:GM12878__ENCFF915DFR: 0.0}" \
    name=k562_high_gm12878_low
```

Tracks not listed in `track_targets` are ignored during optimization (`sparsity_mode: ignore`).

### Key parameters

| Parameter | Description | Default |
|---|---|---|
| `generator.ledidi_params.max_iter` | Maximum optimization steps | 2000 |
| `generator.ledidi_params.lr` | Learning rate | 0.1 |
| `generator.ledidi_params.n_samples` | Sequences sampled per repeat | 10 |
| `generator.ledidi_params.batch_size` | Batch size for optimization | 4 |
| `generator.ledidi_params.early_stopping_iter` | Stop if no improvement for N steps | 500 |
| `generator.target_config.reduce` | How to reduce across output bins | mean |
| `generator.target_config.padding_mode` | Padding for short sequences | random |

### Using a custom model

To generate with a finetuned or retrained model, switch the model config:

```bash
uv run python enhancerdesigner/generate.py \
    generator=ledidi_example \
    model=enformer_from_checkpoint \
    model.checkpoint_path=/path/to/checkpoint.ckpt \
    loss@generator.ledidi_params.output_loss=poisson \
    name=custom_model_generation
```
