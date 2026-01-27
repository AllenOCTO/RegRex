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
# Install uv
pip install uv

# Install enhancer designer
uv pip install enhancerdesigner
```

!!! tip "Why uv?"
    uv is significantly faster than pip and handles dependency resolution more efficiently. It's the recommended installation method for Enhancer Designer.

## Alternative Installation Methods

=== "pip"

    ```bash
    pip install enhancerdesigner
    ```

=== "From Source"

    ```bash
    # Clone the repository
    git clone https://github.com/AllenOCTO/enhancer-designer.git
    cd enhancer-designer

    # Install with uv (recommended)
    uv sync

    # Or with pip
    pip install -e .
    ```

=== "Development Install"

    ```bash
    # Clone and install with dev dependencies
    git clone https://github.com/AllenOCTO/enhancer-designer.git
    cd enhancer-designer

    # Install with dev dependencies
    uv sync --group dev

    # Or with pip
    pip install -e ".[dev]"
    ```

## Platform-Specific Instructions

### Linux

EnhancerDesigner works out of the box on most Linux distributions:

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install python3.11 python3-pip

# Install enhancer designer
pip install uv
uv pip install enhancerdesigner
```

**CUDA Setup (for GPU support):**

```bash
# Check CUDA version
nvidia-smi

# Install PyTorch with matching CUDA version
# For CUDA 11.8:
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1:
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### macOS

```bash
# Install Python 3.11+ (using Homebrew)
brew install python@3.11

# Install enhancer designer
pip install uv
uv pip install enhancerdesigner
```

!!! warning "GPU Support on macOS"
    CUDA is not available on macOS. For GPU acceleration, use Linux or Windows with NVIDIA GPUs, or train on cloud platforms (AWS, GCP, Beaker).

### Windows (WSL Recommended)

We recommend using Windows Subsystem for Linux (WSL2) for the best experience:

```bash
# In WSL2 Ubuntu
sudo apt-get update
sudo apt-get install python3.11 python3-pip

# Install enhancer designer
pip install uv
uv pip install enhancerdesigner
```

For native Windows installation, use the same commands as Linux in PowerShell or Command Prompt.

## Optional Dependencies

### Flash Attention (Faster Training)

Flash Attention can significantly speed up training but requires specific CUDA versions:

```bash
# Install flash attention (CUDA 11.8 or 12.x required)
uv pip install flash-attn>=2.8.3

# Or via dependency group
uv sync --group flash-attn
```

### Jupyter Notebooks

For interactive development:

```bash
# Install notebook dependencies
uv sync --group notebooks

# Or with pip
pip install jupyter ipykernel ipywidgets
```

### Documentation (for Contributors)

To build documentation locally:

```bash
# Install documentation dependencies
uv sync --group docs

# Or with pip
pip install mkdocs mkdocs-material mkdocstrings[python]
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
```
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
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install with uv (handles conflicts better)
pip install uv
uv pip install enhancerdesigner
```

### Zarr Dataset Errors

If you encounter Zarr-related errors:

```bash
# Ensure zarr v3 is installed (not v2)
uv pip install "zarr>=3.1.3"
```

See the [Troubleshooting Guide](../reference/troubleshooting.md) for more solutions.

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
