# OCTO Infrastructure (Beaker)

The general Allen Institute AI Hub and OCTO AI use [Beaker](https://beaker-docs.apps.allenai.org/) for managing compute resources, running experiments, and storing data. This page provides an overview of how to set up and use Beaker for enhancer-designer development and experimentation.

!!! note "Related documentation"
    - For more information on how to use Allen Institute AI Hub resources, see the [AI Hub documentation](https://beaker-docs.alleninstitute.org/).
    - For questions about Allen Institute AI Hub check this [Teams channel](https://teams.microsoft.com/l/channel/19%3A889f5810d2974e44ab7cedd0f8c39fd3%40thread.tacv2/Questions%20and%20Support?groupId=9e239c57-7284-4d47-b203-16836c2064db&tenantId=32669cd6-737f-4b39-8bdd-d6951120d3fc).
    - For OCTO AI related questions, ask in the #compute-chat on Slack.

!!! info "OCTO-specific reference, not part of the package"
    Beaker is internal Allen Institute / OCTO infrastructure, and the `enhancer-designer` codebase is intentionally [infrastructure-independent](index.md). The Beaker images, the `beaker-py` submission script, and the Dockerfiles on this page are therefore **not shipped with the package** — they live here as a copy-paste reference for OCTO users. If you run elsewhere, the same `uv run python enhancerdesigner/...` commands apply. The collapsible blocks below hold the full, OCTO-specific contents.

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

We submit experiments programmatically with [`beaker-py`](https://github.com/allenai/beaker-py) rather than static YAML configs. Building the experiment spec in Python makes parameter sweeps, seed manifests, and code review of the experiment logic much easier.

Because `beaker-py` is OCTO-only tooling, it is **not** a dependency of the package. Install it into your environment when you need it:

```bash
uv add "beaker-py>=2.6.0"
```

Authenticate once by setting `beaker config set user_token YOUR_TOKEN` in your environment (or running `beaker account login`).

#### Compose and submit, step by step

The steps below build and submit a single generation task on the `ed-experiment` image (repo pre-cloned at `/work/enhancer-designer`). Run them in a Python shell or notebook so you can inspect the spec as you go, then submit.

**1. Import the spec builders and the client:**

```python
from beaker import (
    Beaker,
    BeakerEnvVar,
    BeakerExperimentSpec,
    BeakerJobPriority,
    BeakerTaskSpec,
)
```

**2. Point at your workspace, budget, image, and clusters:**

```python
workspace = "ai1/nautilex-ed"
budget = "ai1/nautilex"
image = "kasia/ed-experiment"
clusters = ["ai1/octo-nautilex-aws-h100", "ai1/octo-hub-aws-h200"]
```

**3. Wire up secrets** (must be pre-created in your Beaker workspace):

To create a secret, run:

```bash
# save your WandB API key in a text file, then:
beaker secret write <SECRET_NAME> --workspace <WORKSPACE_NAME> < wandb_key.txt
```

```python
wandb_secret = BeakerEnvVar(name="WANDB_API_KEY", secret="<SECRET_NAME>")
```

**4. Write the setup script** that runs before your command. Uncomment the `git checkout` line to pin a specific branch at runtime:

```python
setup_script = """\
cd /work/enhancer-designer
export HYDRA_FULL_ERROR=1
export HYDRA_OUTPUT_DIR=/output

# Optionally update to a specific branch:
# git fetch origin && git checkout -B my-branch origin/my-branch && uv sync

echo "Branch: $(git rev-parse --abbrev-ref HEAD)"
echo "Commit: $(git rev-parse --short HEAD)"

uv run wandb login --relogin ${WANDB_API_KEY}
"""
```

**5. Build a task spec** — the unit of work that runs on one set of resources:

```python
command = (
    "uv run python enhancerdesigner/generate.py "
    "model=enformer_pretrained "
    "name=example_generation_run "
    "logger.project=nautilex"
)

task = BeakerTaskSpec.new(
    name="example_generation",
    beaker_image=image,
    cluster=clusters,
    priority=BeakerJobPriority.normal,
    command=["bash", "-c"],
    arguments=[setup_script + command],
    env_vars=[wandb_secret],
    resources={"gpuCount": 1},
    result_path="/output",
    preemptible=False,
)
```

!!! tip "Sweeps"
    For a sweep, build one `BeakerTaskSpec` per configuration (e.g. loop over seeds or hyperparameters, varying `name` and `command`) and collect them into a list — all tasks passed to one experiment spec are submitted together.

**6. Assemble the experiment spec and submit it:**

```python
with Beaker.from_env(default_workspace=workspace) as beaker:
    spec = BeakerExperimentSpec(
        description="example-generation",
        tasks=[task],
        budget=budget,
    )
    experiment = beaker.experiment.create(spec=spec)
    print(f"Submitted: {experiment}")
```

Once you have a spec you are happy with, collect these steps into a `submit_experiment.py` so you can re-run it with `python submit_experiment.py`. A ready-to-run reference script will be added here later.

### Environment setup differences

**Beaker sessions (interactive, `ed-session`):**

- Assumes home directory is persistent across executions
- Run `uv sync` once — `uv` tracks your environment automatically

**Beaker experiments (`ed-experiment`):**

- Environment is ephemeral and recreated for each run
- Repo and deps are pre-installed at `/work/enhancer-designer`
- Optionally update to a different branch at runtime (see the setup script above)

## Building your own images

!!! important
    When creating a new workspace, set the appropriate budget:

    ```bash
    beaker workspace set-budget <WORKSPACE_NAME> <BUDGET_NAME>
    ```

Both images are built from the Dockerfiles embedded below. Because they are OCTO-specific, they are kept here rather than in the repository — copy each block into a local `Dockerfile.session` / `Dockerfile.experiment` to build.

First, pull the base CUDA image:

```bash
beaker image pull ai1-fab/cuda12.8-dev-ubuntu22.04-notorch ai1-fab/cuda12.8-dev-ubuntu22.04-notorch
```

**Interactive image (`ed-session`):**

??? note "Dockerfile.session"
    ```dockerfile
    FROM ai1-fab/cuda12.8-dev-ubuntu22.04-notorch:latest

    SHELL ["/bin/bash", "-c"]

    ENV DEBIAN_FRONTEND=noninteractive TZ=America/Los_Angeles

    RUN apt-get update && apt-get install -y \
    texinfo \
    tzdata \
    cowsay \
    fortunes \
    fortune-mod \
    lolcat \
    screen \
    tree \
    pkg-config \
    libfreetype6-dev

    RUN ln -fs /usr/share/zoneinfo/$TZ /etc/localtime && dpkg-reconfigure --frontend noninteractive tzdata

    RUN git clone https://github.com/erkin/ponysay.git /opt/ponysay

    WORKDIR /opt/ponysay
    RUN python3 setup.py --freedom=partial install
    ```

```bash
# from the directory containing Dockerfile.session
docker build -f Dockerfile.session --tag ed-session:cuda12.8-dev-ubuntu22.04-notorch .
beaker image create --name ed-session ed-session:cuda12.8-dev-ubuntu22.04-notorch --workspace <WORKSPACE_NAME>
```

If updating an existing image, delete the old one first to avoid name conflicts:

```bash
beaker image delete <USERNAME>/ed-session
```

**Experiment image (`ed-experiment`):**

The experiment image needs a `GITHUB_TOKEN` (read-only PAT) baked in so that `git pull` works at runtime:

??? note "Dockerfile.experiment"
    ```dockerfile
    FROM ai1-fab/cuda12.8-dev-ubuntu22.04-notorch:latest

    SHELL ["/bin/bash", "-c"]
    ENV DEBIAN_FRONTEND=noninteractive TZ=America/Los_Angeles

    RUN apt-get update && apt-get install -y \
      texinfo tzdata tree pkg-config libfreetype6-dev

    RUN ln -fs /usr/share/zoneinfo/$TZ /etc/localtime && \
      dpkg-reconfigure --frontend noninteractive tzdata

    RUN --mount=type=secret,id=github_token \
      git config --global credential.helper store && \
      echo "https://$(cat /run/secrets/github_token)@github.com" > /root/.git-credentials && \
      git config --global url."https://github.com/".insteadOf "git@github.com:"

    RUN --mount=type=secret,id=github_token \
      mkdir -p /work && \
      git clone "https://$(cat /run/secrets/github_token)@github.com/AllenOCTO/enhancer-designer.git" /work/enhancer-designer && \
      cd /work/enhancer-designer && \
      uv sync

    WORKDIR /work/enhancer-designer
    ```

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

Walk through [Compose and submit, step by step](#compose-and-submit-step-by-step) with the image set to your own and submit the example task. Check that it runs successfully with GPU support — the task should reach the `running` state on your cluster and stream logs in the Beaker UI.
