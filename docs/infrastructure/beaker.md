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
uv pip install "beaker-py>=2.6.0"
# or: pip install "beaker-py>=2.6.0"
```

Authenticate once by setting `BEAKER_TOKEN` in your environment (or running `beaker configure`). Then save the script below as `submit_experiment.py` and run it:

```bash
python submit_experiment.py
```

The example builds a single generation task on the `ed-experiment` image, which has the repo pre-cloned at `/work/enhancer-designer`. To run a specific branch at runtime, edit the `git fetch ... && git checkout ... && uv sync` line in the setup script. To build sweeps, append more `BeakerTaskSpec`s to the experiment spec.

??? example "Full `submit_experiment.py`"
    ```python
    """Submit experiments to Beaker using beaker-py.

    This script demonstrates how to programmatically submit experiments to Beaker
    instead of using YAML experiment configs. Adapt it to your own workflow.

    Requirements:
        uv pip install "beaker-py>=2.6.0"

    Authentication:
        Set BEAKER_TOKEN in your environment, or run `beaker configure` once.

    Usage:
        python submit_experiment.py
    """

    from beaker import (
        Beaker,
        BeakerEnvVar,
        BeakerExperimentSpec,
        BeakerJobPriority,
        BeakerTaskSpec,
    )

    # ── Configuration ────────────────────────────────────────────────────────────

    # Adjust these to your workspace and cluster setup
    WORKSPACE = "ai1/nautilex-ed"
    BUDGET = "ai1/nautilex"
    IMAGE = "kasia/ed-experiment"
    CLUSTERS = ["ai1/octo-nautilex-aws-h100", "ai1/octo-hub-aws-h200"]

    # Secrets (must be pre-created in your Beaker workspace)
    WANDB_SECRET = BeakerEnvVar(name="WANDB_API_KEY", secret="KASIA_WANDB")

    # ── Setup script that runs before the experiment command ─────────────────────

    SETUP_SCRIPT = """\
    cd /work/enhancer-designer
    export HYDRA_FULL_ERROR=1
    export HYDRA_OUTPUT_DIR=/output

    # Optionally update to a specific branch:
    # git fetch origin && git checkout -B my-branch origin/my-branch && uv sync

    echo "Branch: $(git rev-parse --abbrev-ref HEAD)"
    echo "Commit: $(git rev-parse --short HEAD)"

    uv run wandb login --relogin ${WANDB_API_KEY}
    """

    # ── Experiment definitions ───────────────────────────────────────────────────


    def make_generation_task(
        name: str,
        command: str,
        gpu_count: int = 1,
        preemptible: bool = False,
    ) -> BeakerTaskSpec:
        """Create a Beaker task spec for a generation experiment."""
        return BeakerTaskSpec.new(
            name=name,
            beaker_image=IMAGE,
            cluster=CLUSTERS,
            priority=BeakerJobPriority.normal,
            command=["bash", "-c"],
            arguments=[SETUP_SCRIPT + command],
            env_vars=[WANDB_SECRET],
            resources={"gpuCount": gpu_count},
            result_path="/output",
            preemptible=preemptible,
        )


    def submit_experiment(name: str, tasks: list[BeakerTaskSpec]) -> str:
        """Submit an experiment to Beaker and return its ID."""
        with Beaker.from_env(default_workspace=WORKSPACE) as beaker:
            spec = BeakerExperimentSpec(
                description=name,
                tasks=tasks,
                budget=BUDGET,
            )
            experiment = beaker.experiment.create(spec=spec)
            return str(experiment)


    # ── Example: single generation run ──────────────────────────────────────────

    if __name__ == "__main__":
        task = make_generation_task(
            name="example_generation",
            command=(
                "uv run python enhancerdesigner/generate.py "
                "model=enformer_pretrained "
                "name=example_generation_run "
                "logger.project=nautilex"
            ),
        )

        experiment_id = submit_experiment("example-generation", [task])
        print(f"Submitted: {experiment_id}")
    ```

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

Save the `submit_experiment.py` script from [Running experiments](#running-experiments) (be sure to change the image to your own) and submit it. Check that it runs successfully with GPU support:

```bash
uv pip install "beaker-py>=2.6.0"  # if not already installed
python submit_experiment.py
```
