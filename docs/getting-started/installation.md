# Installation

This guide will help you install Enhancer Designer and its dependencies on your system.

## Prerequisites

Before installing Enhancer Designer, ensure you have:

- **Python 3.11 or higher**
- **CUDA 11.8+ or 12.x** (for GPU support, recommended)
- **16GB+ RAM** (32GB+ recommended for training)
- **50GB+ disk space** (for datasets and models)

## Quick Install

The fastest way to install Enhancer Designer is using [uv](https://docs.astral.sh/uv/), a fast Python package manager:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install enhancer designer
git clone git@github.com:AllenOCTO/enhancer-designer.git
# or:
# git clone https://github.com/AllenOCTO/enhancer-designer.git
cd enhancer-designer
uv sync
```

!!! tip "Why uv?"
    uv is significantly faster than pip and handles dependency resolution more efficiently. It's the recommended installation method for Enhancer Designer.

## Optional Dependencies

### Flash Attention (faster training for Borzoi models)

Flash Attention can significantly speed up training but sadly, for some reason it is missing `Pytorch` as a build dependency, which causes issues when using build isolation.

```bash
# first install dependencies w/o flash-attn
uv sync --no-group flash-attn

#  then install flash-attn
uv sync --all-groups --no-build-isolation
```

!!! tip
    The `--no-build-isolation` flag allows flash-attn to use the already-installed PyTorch during its build process.

### Jupyter Notebooks

For interactive development:

```bash
# Install notebook dependencies
uv sync --group notebooks
```

### Documentation (for Contributors)

To build documentation locally:

```bash
# Install documentation dependencies
uv sync --group docs
```

## Verify Installation

Check that Enhancer Designer is installed correctly:

```python
# Test import
import enhancerdesigner
print(enhancerdesigner.__version__)

# Test PyTorch and CUDA
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")

# Test model import
from enhancerdesigner.models.enformer import EnformerWrapper
print("Successfully imported EnformerWrapper")
```

Expected output:

```console
0.1.1
PyTorch version: 2.8.0
CUDA available: True
CUDA version: 12.1
Successfully imported EnformerWrapper
```

## Troubleshooting

### CUDA Out of Memory

If you encounter CUDA out of memory errors:

1. **Reduce batch size** in configuration:

   ```bash
   uv run python enhancerdesigner/train.py data.batch_size=2
   ```

2. **Enable gradient checkpointing**:

   ```bash
   uv run python enhancerdesigner/train.py model.use_checkpointing=true
   ```

3. **Use CPU** (slower but no memory limits):

   ```bash
   uv run python enhancerdesigner/train.py trainer.accelerator=cpu
   ```

### Import Errors

If you see `ModuleNotFoundError`:

```bash
# Reinstall with verbose output
uv pip install --reinstall enhancerdesigner -v

# Or clear cache and reinstall
uv cache clean
uv pip install enhancerdesigner
```

### Version Conflicts

If you encounter dependency conflicts:

```bash
# Create a fresh virtual environment
rm -rf .venv

# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install enhancerdesigner
uv sync
```

## Next Steps

Now that you have Enhancer Designer installed, you can:

- [Quick Start Guide](quick-start.md): Run your first model in 5 minutes
- [Core Concepts](core-concepts.md): Learn about the architecture
- [Examples](../examples/01-inference.md): Complete runnable workflows

## Getting Help

If you encounter issues:

- Check the [Troubleshooting Guide](../reference/troubleshooting.md)
- Search [GitHub Issues](https://github.com/AllenOCTO/enhancer-designer/issues)
- Open a [new issue](https://github.com/AllenOCTO/enhancer-designer/issues/new)
