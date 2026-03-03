# CodeOcean

!!! note "Placeholder"
    This section will be expanded with detailed CodeOcean setup instructions.

[CodeOcean](https://codeocean.com/) provides reproducible compute capsules for scientific workflows.

## Overview

- Create a capsule with a Python 3.12+ environment and GPU support
- Install dependencies with `uv sync` in the capsule's setup script
- Mount datasets as CodeOcean data assets
- Use the standard `uv run python enhancerdesigner/train.py ...` entry points

## Quick reference

```bash
# In capsule setup script
curl -LsSf https://astral.sh/uv/install.sh | sh
cd /code
uv sync

# Run training
uv run python enhancerdesigner/train.py \
    data=your_config \
    name=codeocean_run
```

Detailed setup instructions, including data asset configuration and result publishing, will be added as we establish CodeOcean workflows.
