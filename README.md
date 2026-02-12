# enhancer designer

![Tests](badges/tests.svg)  ![Coverage](badges/coverage.svg)

Codebase for designing enhancer sequences and continuously improving models through experimental validation using a lab-in-the-loop approach.

## Installing the environment

Make sure you have `uv` installed following the instructions in the [uv documentation](https://docs.astral.sh/uv/).
For example, on a Unix-based system:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the repository:

```bash
git clone git@github.com:AllenOCTO/enhancer-designer.git
# or:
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

## Preparing the data

This repository includes code for preparing ML-ready zarr datasets from raw genomic data.
You will need:

* fasta files with genome sequences
* bed files with genomic regions of interest (e.g., consensus peaks or sliding windows)
* bigwig files with signal tracks

Instructions for generating zarr datasets:

* Single-species: `./docs/data_prep/single-species.md`
* Multi-species: `./docs/data_prep/multi-species.md`

## Training a model

Quick test with the toy dataset:

```bash
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    trainer.max_epochs=5 \
    scheduler=linear_warmup_linear_decay \
    name=single-species_fast_test
```

`lightning` automatically selects available GPUs. To specify the number of GPUs use the `trainer.devices=N` overwrite.

### Training on beaker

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
from enhancerdesigner.interpretability import deep_lift_shap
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
from enhancerdesigner.interpretability import marginalize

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


## Generating sequences

The codebase includes tools for generating synthetic sequences, currently using [ledidi](https://github.com/jmschrei/ledidi/tree/master). To generate sequences, use the `generate` module.

```bash
uv run python enhancerdesigner/generate.py
```