# Beaker image setup guide

This guide covers setting up and using the Beaker images for the EnhancerDesigner project.

## Overview

We maintain **two images**, both built on `ai1-fab/cuda12.8-dev-ubuntu22.04-notorch`:

| Image | Purpose | Includes repo? | Use case |
|-------|---------|----------------|----------|
| `base` | Interactive sessions | No | Development, debugging, exploration |
| `base-submission` | Experiments | Yes (`main` branch, `uv sync` pre-run) | Training runs, generation, evaluation |

> [!NOTE]
> `base` is intentionally minimal -- install your Python environment via `uv sync` inside the container and keep the environment persistent across sessions in your home directory [note: this might not be available for all Beaker compute, check if home is persistent and session allowed]. `base-submission` ships with the repo and dependencies pre-installed, and supports `git pull` out of the box (read-only PAT baked in).

### Environment setup differences

**Beaker sessions (interactive, `base` image):**

- Assumes home directory is persistent across executions
- Run `uv sync` once -- `uv` tracks your environment automatically

**Beaker experiments (`base-submission` image):**

- Environment is ephemeral and recreated for each run
- Repo and deps are pre-installed at `/work/enhancer-designer`
- Optionally update to a different branch at runtime (see experiment config below)

**Default configuration:**

- Workspace: `ai1/EnhancerDesigner` # change to your workspace; remember to build and push the images to the same workspace or make them public
- Username: `kasia` # change to your username if you are building your own images or running in a different workspace
- Interactive image: `base`
- Experiment image: `base-submission`

## Quick start

### Interactive session

```bash
beaker session create --gpus N_GPUS --workspace ai1/EnhancerDesigner --image beaker://kasia/base --detach /bin/bash
```

> [!TIP]
> The `--detach` flag is optional. It starts the session in the background so you can attach later (e.g., with VSCode).

### Running experiments

Use the provided `example_experiment.yaml` as a starting point:

```bash
beaker experiment create --workspace ai1/EnhancerDesigner -f example_experiment.yaml
```

The experiment config uses `base-submission`, which has the repo pre-cloned at `/work/enhancer-designer`. To update to a specific branch at runtime, uncomment and edit the following section of the config:

```yaml
tasks:
  - name: testing_generation
    # ...
    command: [bash, -c]
    arguments:
      - |
      # ...
      # If you want to use specific branch or version of the code, you can uncomment and modify the following lines:
      echo -e "\n=== Package Installation ==="
      git fetch origin
      # change the branch name as needed
      git checkout -B refactor/finetune origin/refactor/finetune
      uv sync
```

See `example_experiment.yaml` for the full configuration including GPU setup, secrets, and the experiment script.

## Building your own images

### Set workspace budget

> [!IMPORTANT]
> When creating a new workspace, make sure you use the appropriate budget:
>
> ```bash
> beaker workspace set-budget <WORKSPACE_NAME> <BUDGET_NAME>
> ```

### Build the images

First, pull the base CUDA image:

```bash
cd beaker/image
beaker image pull ai1-fab/cuda12.8-dev-ubuntu22.04-notorch ai1-fab/cuda12.8-dev-ubuntu22.04-notorch
```

**Interactive image (`base`):**

```bash
docker build -f Dockerfile.interactive --tag base:cuda12.8-dev-ubuntu22.04-notorch .
beaker image create --name base base:cuda12.8-dev-ubuntu22.04-notorch --workspace <WORKSPACE_NAME>
```

**Submission image (`base-submission`):**

You need to provide a `GITHUB_TOKEN`, which can be read from Beaker secrets. This is a read-only PAT used for `git pull` at runtime in the submission image.

```bash
docker build -f Dockerfile.submission \
  --build-arg GITHUB_TOKEN=$(beaker secret read ED_GITHUB_TOKEN --workspace ai1/EnhancerDesigner) \
  --tag base-submission:cuda12.8-dev-ubuntu22.04-notorch .
beaker image create --name base-submission base-submission:cuda12.8-dev-ubuntu22.04-notorch --workspace <WORKSPACE_NAME>
```

> [!NOTE]
> The `GITHUB_TOKEN` is a read-only PAT baked into the submission image so that `git pull` works at runtime. Rotate the PAT if it is ever exposed outside the team.

## Verifying your setup

Submit the `example_experiment.yaml` experiment and check that it runs successfully with GPU support.
