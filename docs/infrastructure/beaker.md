# OCTO Infrastructure (Beaker)

!!! note "Placeholder"
    This section will be expanded with detailed Beaker setup instructions.

[Beaker](https://beaker-docs.apps.allenai.org/) is used for running experiments on AI2's OCTO infrastructure.

## Overview

- Beaker experiment configs are in `beaker/experiments/`
- Docker image setup is documented in `beaker/image/README.md`
- The repo uses a read-only GitHub token (`ED_GITHUB_TOKEN` secret in the `ai2/EnhancerDesigner` workspace) for cloning inside containers

## Quick reference

```bash
# Read the GitHub token
beaker secret read ED_GITHUB_TOKEN --workspace ai2/EnhancerDesigner

# Clone inside a container
git clone "https://${GITHUB_TOKEN}@github.com/AllenOCTO/enhancer-designer.git" /work/enhancer-designer

# W&B logging requires WANDB_API_KEY secret
uv run wandb login --relogin ${WANDB_API_KEY}
```

## Beaker experiment YAML

```yaml
envVars:
  - name: GITHUB_TOKEN
    secret: ED_GITHUB_TOKEN
  - name: WANDB_API_KEY
    secret: WANDB_API_KEY
```

See `beaker/experiments/` for full examples.
