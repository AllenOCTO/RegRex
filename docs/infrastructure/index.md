# Infrastructure

!!! tldr
    The codebase is infrastructure-independent. Below are setup instructions for the two most commonly used platforms.

## Design principle

Enhancer Designer runs anywhere with Python 3.12+ and a GPU. The same `uv run python enhancerdesigner/train.py ...` command works on a laptop, a lab server, or a cloud cluster. Infrastructure-specific configuration (Docker images, job specs, storage mounts) is kept separate from the core codebase.

---

## OCTO Infrastructure (Beaker)

!!! note "Placeholder"
    This section will be expanded with detailed Beaker setup instructions.

[Beaker](https://beaker-docs.apps.allenai.org/) is used for running experiments on AI2's OCTO infrastructure.

### Overview

- Beaker experiment configs are in `beaker/experiments/`
- Docker image setup is documented in `beaker/image/README.md`
- The repo uses a read-only GitHub token (`ED_GITHUB_TOKEN` secret in the `ai2/EnhancerDesigner` workspace) for cloning inside containers

### Quick reference

```bash
# Read the GitHub token
beaker secret read ED_GITHUB_TOKEN --workspace ai2/EnhancerDesigner

# Clone inside a container
git clone "https://${GITHUB_TOKEN}@github.com/AllenOCTO/enhancer-designer.git" /work/enhancer-designer

# W&B logging requires WANDB_API_KEY secret
uv run wandb login --relogin ${WANDB_API_KEY}
```

### Beaker experiment YAML

```yaml
envVars:
  - name: GITHUB_TOKEN
    secret: ED_GITHUB_TOKEN
  - name: WANDB_API_KEY
    secret: WANDB_API_KEY
```

See `beaker/experiments/` for full examples.

---

## CodeOcean

!!! note "Placeholder"
    This section will be expanded with detailed CodeOcean setup instructions.

[CodeOcean](https://codeocean.com/) provides reproducible compute capsules for scientific workflows.

### Overview2

- Create a capsule with a Python 3.12+ environment and GPU support
- Install dependencies with `uv sync` in the capsule's setup script
- Mount datasets as CodeOcean data assets
- Use the standard `uv run python enhancerdesigner/train.py ...` entry points

### Quick reference2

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
