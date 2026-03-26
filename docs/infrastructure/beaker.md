# OCTO Infrastructure (Beaker)

The OCTO AI and Allen Institute AI Hub use [Beaker](https://beaker-docs.apps.allenai.org/) for managing compute resources, running experiments, and storing data. This page provides an overview of how to set up and use Beaker for enhancer-designer development and experimentation.

!! note "Related documentation"
    - For more information on how to use Allen Institute AI Hub resources, see the [AI Hub documentation](https://beaker-docs.alleninstitute.org/).
    - For questions about Allen Institute AI Hub check this [Teams channel](https://teams.microsoft.com/l/channel/19%3A889f5810d2974e44ab7cedd0f8c39fd3%40thread.tacv2/Questions%20and%20Support?groupId=9e239c57-7284-4d47-b203-16836c2064db&tenantId=32669cd6-737f-4b39-8bdd-d6951120d3fc).
    - For OCTO AI realted questions, ask in the #compute-chat on Slack.

## Overview

We maintain two Docker images, both built on `ai1-fab/cuda12.8-dev-ubuntu22.04-notorch`:

| Image | Purpose | Includes repo? | Use case |
|-------|---------|----------------|----------|
| `ed-session` | Interactive sessions | No | Development, debugging, exploration |
| `ed-experiment` | Experiments | Yes (`main` branch, `uv sync` pre-run) | Training runs, generation, evaluation |

!!! note
    `ed-session` is intentionally minimal — install your Python environment via `uv sync` inside the container and keep it persistent across sessions in your home directory. `ed-experiment` ships with the repo and dependencies pre-installed at `/work/enhancer-designer`, and supports `git pull` out of the box (read-only PAT baked in).

**Default configuration:**

| Setting | Value |
|---------|-------|
| Workspace | `ai1/nautilex-ed` |
| Username | `kasia` |
| Interactive image | `ed-session` |
| Experiment image | `ed-experiment` |

Change the workspace and username if you are building your own images or running in a different workspace.

## Quick start

### Interactive session

```bash
beaker session create \
  --gpus N_GPUS \
  --workspace ai1/nautilex-ed \
  --image beaker://kasia/ed-session \
  --detach /bin/bash
```

!!! tip
    The `--detach` flag starts the session in the background so you can attach later (e.g. with VSCode).

### Running experiments

Use `beaker/example_experiment.yaml` as a starting point:

```bash
beaker experiment create --workspace ai1/nautilex-ed -f beaker/example_experiment.yaml
```

The experiment config uses `ed-experiment`, which has the repo pre-cloned at `/work/enhancer-designer`. To update to a specific branch at runtime, uncomment and edit the branch checkout section in the YAML:

```yaml
arguments:
  - |
    # If you want to use a specific branch or version of the code:
    echo -e "\n=== Package Installation ==="
    git fetch origin
    git checkout -B my-branch origin/my-branch
    uv sync
```

See `beaker/example_experiment.yaml` for the full configuration including GPU setup, secrets, and the experiment script.

### Environment setup differences

**Beaker sessions (interactive, `ed-session`):**

- Assumes home directory is persistent across executions
- Run `uv sync` once — `uv` tracks your environment automatically

**Beaker experiments (`ed-experiment`):**

- Environment is ephemeral and recreated for each run
- Repo and deps are pre-installed at `/work/enhancer-designer`
- Optionally update to a different branch at runtime (see above)

## Building your own images

!!! important
    When creating a new workspace, set the appropriate budget:

    ```bash
    beaker workspace set-budget <WORKSPACE_NAME> <BUDGET_NAME>
    ```

First, pull the base CUDA image:

```bash
beaker image pull ai1-fab/cuda12.8-dev-ubuntu22.04-notorch ai1-fab/cuda12.8-dev-ubuntu22.04-notorch
```

**Interactive image (`ed-session`):**

```bash
# from the beaker/ directory
docker build -f Dockerfile.session --tag ed-session:cuda12.8-dev-ubuntu22.04-notorch .
beaker image create --name ed-session ed-session:cuda12.8-dev-ubuntu22.04-notorch --workspace <WORKSPACE_NAME>
```

If updating an existing image, delete the old one first to avoid name conflicts:

```bash
beaker image delete <USERNAME>/ed-session
```

**Experiment image (`ed-experiment`):**

The experiment image needs a `GITHUB_TOKEN` (read-only PAT) baked in so that `git pull` works at runtime:

```bash
export GITHUB_TOKEN=$(beaker secret read ED_GITHUB_TOKEN --workspace ai1/nautilex-ed)

docker build -f Dockerfile.experiment \
  --secret id=github_token,env=GITHUB_TOKEN \
  --tag ed-experiment:cuda12.8-dev-ubuntu22.04-notorch .

beaker image create --name ed-experiment ed-experiment:cuda12.8-dev-ubuntu22.04-notorch --workspace <WORKSPACE_NAME>
```

!!! warning
    Rotate the `GITHUB_TOKEN` PAT if it is ever exposed outside the team.

## Verifying your setup

Submit the example experiment (be sure to change the image to your own) and check that it runs successfully with GPU support:

```bash
beaker experiment create beaker/example_experiment.yaml --workspace <WORKSPACE_NAME>
```
