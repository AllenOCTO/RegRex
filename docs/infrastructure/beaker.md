# OCTO Infrastructure (Beaker)

The general Allen Institute AI Hub and OCTO AI use [Beaker](https://beaker-docs.apps.allenai.org/) for managing compute resources, running experiments, and storing data. This page provides an overview of how to set up and use Beaker for RegRex development and experimentation.

!!! note "Related documentation"
    - For more information on how to use Allen Institute AI Hub resources, see the [AI Hub documentation](https://beaker-docs.alleninstitute.org/).
    - For questions about Allen Institute AI Hub check the appropriate Teams channel.
    - For OCTO AI related questions, ask in the #compute-chat on Slack.

!!! info "OCTO-specific reference, not part of the package"
    Beaker is internal Allen Institute / OCTO infrastructure, and the `RegRex` codebase is intentionally [infrastructure-independent](index.md). The Beaker images, the `beaker-py` submission script, and the Dockerfiles on this page are therefore **not shipped with the package** — they live here as a copy-paste reference for OCTO users. If you run elsewhere, the same `uv run python regrex/...` commands apply. The collapsible blocks below hold the full, OCTO-specific contents.

## Overview

We maintain two Docker images, both built on `ai1-fab/cuda12.8-dev-ubuntu22.04-notorch`:

| Image | Purpose | Includes repo? | Use case |
|-------|---------|----------------|----------|
| `rr-session` | Interactive sessions | No | Development, debugging, exploration |
| `rr-experiment` | Experiments | Yes (`main` branch, `uv sync` pre-run) | Training runs, generation, evaluation |

!!! note
    `rr-session` is intentionally minimal — install your Python environment via `uv sync` inside the container and keep it persistent across sessions in your home directory. `rr-experiment` ships with the repo and dependencies pre-installed at `/work/RegRex`, and supports `git pull` out of the box (read-only PAT baked in).

**Default configuration:**

| Setting | Value |
|---------|-------|
| Workspace | `ai1/RegRex` |
| Username | `kasia` |
| Interactive image | `rr-session` |
| Experiment image | `rr-experiment` |

Change the workspace and username if you are building your own images or running in a different workspace.

## Quick start

### Interactive session

```bash
beaker session create \
  --gpus N_GPUS \
  --workspace ai1/RegRex \
  --image beaker://kasia/rr-session \
  --detach /bin/bash
```

!!! tip
    The `--detach` flag starts the session in the background so you can attach later (e.g. with VSCode).

### Running experiments

We submit experiments programmatically with [`beaker-py`](https://github.com/allenai/beaker-py) rather than static YAML configs. Building the experiment spec in Python makes parameter sweeps, seed manifests, and code review of the experiment logic much easier.

Because `beaker-py` is OCTO-only tooling, it is **not** a dependency of the package. Install it into your environment when you need it:

```bash
uv pip install "beaker-py>=2.6.0"
```

Authenticate once by setting `beaker config set user_token YOUR_TOKEN` in your environment (or running `beaker account login`).

#### Compose and submit, step by step

The steps below build and submit a single generation task on the `rr-experiment` image (repo pre-cloned at `/work/RegRex`). Run them in a Python shell or notebook so you can inspect the spec as you go, then submit.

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
workspace = "ai1/RegRex"
budget = "ai1/octo.ai"
image = "kasia/rr-experiment"
clusters = ["ai1/octo.ai-aws-g6e"]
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
cd /work/RegRex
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
    "uv run python regrex/generate.py "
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

**Beaker sessions (interactive, `rr-session`):**

- Assumes home directory is persistent across executions
- Run `uv sync` once — `uv` tracks your environment automatically

**Beaker experiments (`rr-experiment`):**

- Environment is ephemeral and recreated for each run
- Repo and deps are pre-installed at `/work/RegRex`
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

**Interactive image (`rr-session`):**

??? note "Dockerfile.session"
    ```dockerfile
    FROM ai1-fab/cuda12.8-dev-ubuntu22.04-notorch:latest

    SHELL ["/bin/bash", "-c"]

    ENV DEBIAN_FRONTEND=noninteractive TZ=America/Los_Angeles

    # The base image ships a LunarG Vulkan source for 1.3.275, which LunarG has
    # since retired -- the repo no longer serves a Release file and apt-get
    # update fails hard. Nothing here needs Vulkan, so drop the source.
    RUN rm -f /etc/apt/sources.list.d/lunarg-vulkan-*.list && \
    apt-get update && apt-get install -y \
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
docker build -f Dockerfile.session --tag rr-session:cuda12.8-dev-ubuntu22.04-notorch .
beaker image create --name rr-session rr-session:cuda12.8-dev-ubuntu22.04-notorch --workspace <WORKSPACE_NAME>
```

If updating an existing image, delete the old one first to avoid name conflicts:

```bash
beaker image delete <USERNAME>/rr-session
```

**Experiment image (`rr-experiment`):**

The experiment image needs a `GITHUB_TOKEN` (read-only PAT) baked in so that `git pull` works at runtime:

??? note "Dockerfile.experiment"
    ```dockerfile
    FROM ai1-fab/cuda12.8-dev-ubuntu22.04-notorch:latest

    SHELL ["/bin/bash", "-c"]
    ENV DEBIAN_FRONTEND=noninteractive TZ=America/Los_Angeles

    # `uv sync` re-locks whenever uv.lock disagrees with pyproject.toml, which
    # rewrites the file and leaves a dirty working tree -- the runtime
    # `git checkout` of a feature branch then aborts on "local changes to
    # uv.lock". The release workflow now keeps the two in sync, so this is
    # defence in depth; it also gives experiment jobs exactly the locked
    # dependencies rather than a fresh resolution.
    ENV UV_FROZEN=1

    # The base image ships a LunarG Vulkan source for 1.3.275, which LunarG has
    # since retired -- the repo no longer serves a Release file and apt-get
    # update fails hard. Nothing here needs Vulkan, so drop the source.
    RUN rm -f /etc/apt/sources.list.d/lunarg-vulkan-*.list && \
      apt-get update && apt-get install -y \
      texinfo tzdata tree pkg-config libfreetype6-dev

    RUN ln -fs /usr/share/zoneinfo/$TZ /etc/localtime && \
      dpkg-reconfigure --frontend noninteractive tzdata

    RUN --mount=type=secret,id=github_token \
      git config --global credential.helper store && \
      echo "https://$(cat /run/secrets/github_token)@github.com" > /root/.git-credentials && \
      git config --global url."https://github.com/".insteadOf "git@github.com:"

    RUN --mount=type=secret,id=github_token \
      mkdir -p /work && \
      git clone "https://$(cat /run/secrets/github_token)@github.com/AllenOCTO/RegRex.git" /work/RegRex && \
      cd /work/RegRex && \
      uv sync --frozen && \
      git diff --exit-code

    WORKDIR /work/RegRex
    ```

    The trailing `git diff --exit-code` fails the build if anything in the clone
    was modified during `uv sync`. The image is only useful if its working tree
    is pristine, so it is better to find out at build time than when a job's
    `git checkout` aborts halfway through a run.

```bash
export GITHUB_TOKEN=$(beaker secret read ED_GITHUB_TOKEN --workspace ai1/nautilex-ed)

docker build -f Dockerfile.experiment \
  --secret id=github_token,env=GITHUB_TOKEN \
  --tag rr-experiment:cuda12.8-dev-ubuntu22.04-notorch .

beaker image create --name rr-experiment rr-experiment:cuda12.8-dev-ubuntu22.04-notorch --workspace <WORKSPACE_NAME>
```

!!! warning
    Rotate the `GITHUB_TOKEN` PAT if it is ever exposed outside the team.

## Verifying your setup

Walk through [Compose and submit, step by step](#compose-and-submit-step-by-step) with the image set to your own and submit the example task. Check that it runs successfully with GPU support — the task should reach the `running` state on your cluster and stream logs in the Beaker UI.

After rebuilding an image and before pushing it to Beaker, check that the working tree stays pristine across a branch switch — an experiment image is only useful if jobs can `git checkout` the branch they are meant to run:

```bash
docker run --rm --entrypoint /bin/bash <IMAGE_TAG> -c '
  cd /work/RegRex
  git status --porcelain          # must print nothing
  git fetch origin && git checkout -B dev origin/dev
  uv sync && git status --porcelain   # must still print nothing
  uv run python -c "import regrex, torch; print(torch.__version__)"
'
```
