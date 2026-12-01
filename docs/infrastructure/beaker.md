# OCTO Infrastructure (Beaker)

The general Allen Institute AI Hub and OCTO AI use [Beaker](https://beaker-docs.apps.allenai.org/) for managing compute resources, running experiments, and storing data. This page provides an overview of how to set up and use Beaker for RegRex development and experimentation.

!!! note "Related documentation"
    - For more information on how to use Allen Institute AI Hub resources, see the [AI Hub documentation](https://beaker-docs.alleninstitute.org/).
    - For questions about Allen Institute AI Hub check the appropriate Teams channel.
    - For OCTO AI related questions, ask in the #compute-chat on Slack.

!!! info "OCTO-specific reference, not part of the package"
    Beaker is internal Allen Institute / OCTO infrastructure, and the `RegRex` codebase is intentionally [infrastructure-independent](index.md). The Beaker images, the `beaker-py` submission script, and the Dockerfiles on this page are therefore **not shipped with the package** — they live here as a copy-paste reference for OCTO users. If you run elsewhere, the same `uv run python regrex/...` commands apply. The collapsible blocks below hold the full, OCTO-specific contents.

## Overview

We maintain three Docker images, all built on `ai1-fab/cuda12.8-dev-ubuntu22.04-notorch`:

| Image | Purpose | Includes repo? | Use case |
|-------|---------|----------------|----------|
| `rr-session` | Interactive sessions | No | Development, debugging, exploration |
| `rr-experiment` | Experiments | Yes (`main` branch, `uv sync` pre-run) | Training runs, generation, evaluation |
| `rr-experiment-flash-attn` | Experiments with flash-attn | Yes (`rr-experiment` plus `flash-attn`) | Borzoi runs with `use_flash_attention=true` |

!!! note
    `rr-session` is intentionally minimal — install your Python environment via `uv sync` inside the container and keep it persistent across sessions in your home directory. `rr-experiment` ships with the repo and dependencies pre-installed at `/work/RegRex`. The image contains no GitHub credential; inject `RR_GITHUB_TOKEN` into a task as `GITHUB_TOKEN` when fetching another commit.

**Default configuration:**

| Setting | Value |
|---------|-------|
| Workspace | `ai1/RegRex` |
| Username | `kasia` |
| Interactive image | `rr-session` |
| Experiment image | `rr-experiment` |
| Flash-attn experiment image | `rr-experiment-flash-attn` |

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
wandb_secret = BeakerEnvVar(name="WANDB_API_KEY", secret="<WANDB_SECRET_NAME>")
github_secret = BeakerEnvVar(name="GITHUB_TOKEN", secret="RR_GITHUB_TOKEN")
```

Copy a rotated token between workspaces through a private temporary file. Require
a successful, non-empty read before invoking the destination writer, so a failed
read cannot replace the existing secret. Pass the token through standard input,
not as a command argument:

```bash
(
  set -euo pipefail
  umask 077
  token_file=$(mktemp)
  trap 'rm -f "$token_file"' EXIT
  beaker secret read RR_GITHUB_TOKEN --workspace SOURCE_WORKSPACE > "$token_file"
  test -s "$token_file"
  beaker secret write RR_GITHUB_TOKEN --workspace DESTINATION_WORKSPACE < "$token_file"
)
```

**4. Write the setup script** that runs before your command. Replace `COMMIT_SHA`
with a full commit SHA reachable from `dev`, or change the fetched branch to the
one containing your commit:

```python
setup_script = """\
set -euo pipefail
cd /work/RegRex
export HYDRA_FULL_ERROR=1
export HYDRA_OUTPUT_DIR=/output

git fetch origin dev
unset GITHUB_TOKEN
git checkout --detach COMMIT_SHA
uv sync --frozen

echo "Commit: $(git rev-parse HEAD)"
"""
```

After the authenticated fetch, use ordinary Git checkout commands:

```bash
# Reproducible experiment: run one exact revision.
git checkout --detach COMMIT_SHA

# Branch test: reset the local branch to the fetched remote branch.
git checkout -B BRANCH_NAME origin/BRANCH_NAME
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
    env_vars=[wandb_secret, github_secret],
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

Once you have a spec you are happy with, collect these steps into a `submit_experiment.py` so you can re-run it with `python submit_experiment.py`.

### Environment setup differences

**Beaker sessions (interactive, `rr-session`):**

- Assumes home directory is persistent across executions
- Run `uv sync` once — `uv` tracks your environment automatically

**Beaker experiments (`rr-experiment`):**

- Environment is ephemeral and recreated for each run
- Repo and deps are pre-installed at `/work/RegRex`
- Optionally update to a different branch at runtime (see the setup script above)

**Beaker experiments with flash-attn (`rr-experiment-flash-attn`):**

- Same as `rr-experiment`, with `flash-attn` compiled against the image's torch
- Use the [flash-attn setup script](#flash-attn-experiment-image) instead of the one above

## Running the GPU test workload

`scripts/submit_beaker_workload.py gpu-tests` runs the test suite on a Beaker GPU job,
`heavy` tests included, waits for it, downloads its results and summarizes the passed,
skipped and failed counts of both passes. The `gpu-heavy` CI workflow
(`.github/workflows/gpu-tests-beaker.yaml`) uses the same command. To run it from a host
with Beaker credentials, archive the exact revision to test and submit it:

```bash
git archive --format=tar --output=/tmp/regrex-source.tar HEAD
uv run --with 'beaker-py>=2.6,<3' python scripts/submit_beaker_workload.py gpu-tests \
    --commit-sha "$(git rev-parse HEAD)" --organization ai1 --workspace ai1/RegRex-CI \
    --budget ai1/octo.ai --image ai1-fab/cuda12.8-dev-ubuntu22.04-notorch \
    --cluster ai1/octo.ai-aws-g6e --gpu-count 2 --source-archive /tmp/regrex-source.tar \
    --output-dir build/beaker-gpu-tests --tests tests/integration/test_gpu_public_workflows.py
```

- `--tests` narrows the workload's two pytest passes, every test but `heavy` and then
  `heavy` with `--run-heavy`, to the given paths or node IDs; without it the job runs the
  whole suite. A selection may leave one of the two passes with nothing to run (a
  heavy-only or ordinary-only selection does); a selection that neither pass collects
  fails the job.
- `--cluster` may be repeated to let Beaker choose among clusters. The CI workflow uses
  `ai1/octo.ai-aws-g6e`; `ai1/octo.ai-aws-p5en` (H200) also runs the workload when no
  g6e node is free.
- `--output-dir` receives the job's results, including for a failed job: `junit-suite.xml`
  and `junit-heavy.xml`. Test cases that record evidence, such as the
  [public GPU workflow witnesses](../contributing/training-acceptance.md#public-gpu-workflow-witnesses),
  carry their device, precision, checkpoint identity, tolerances and peak memory as
  test-case properties.
- A skipped test was not run. Read the skip reasons before treating a green run as
  coverage of a GPU path.

`--dry-run` validates the arguments and logs the experiment spec without submitting it.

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

When replacing an image, upload and test a candidate before changing the stable name:

```bash
beaker image create \
  --name rr-session-candidate \
  --workspace <WORKSPACE_NAME> \
  rr-session:cuda12.8-dev-ubuntu22.04-notorch
```

**Experiment image (`rr-experiment`):**

The experiment image uses a [BuildKit secret](https://docs.docker.com/build/building/secrets/) to clone the private repository. It
contains a credential helper that reads `GITHUB_TOKEN` from the environment, but
contains no token. The clone URL and Git configuration remain credential free;
tasks inject `RR_GITHUB_TOKEN` as `GITHUB_TOKEN` when they fetch at runtime.

??? note "Dockerfile.experiment"
    ```dockerfile
    FROM ai1-fab/cuda12.8-dev-ubuntu22.04-notorch:latest

    SHELL ["/bin/bash", "-c"]
    ENV DEBIAN_FRONTEND=noninteractive TZ=America/Los_Angeles

    # `uv sync` re-locks whenever uv.lock disagrees with pyproject.toml, which
    # rewrites the file and leaves a dirty working tree -- the runtime
    # `git checkout` of a feature branch then aborts on "local changes to
    # uv.lock". The release workflow keeps the two in sync, so this is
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

    RUN printf '%s\n' \
          '#!/bin/sh' \
          'if [ "$1" = get ]; then' \
          '  : "${GITHUB_TOKEN:?GITHUB_TOKEN is required for GitHub access}"' \
          '  printf "%s\n" username=x-access-token "password=$GITHUB_TOKEN"' \
          'fi' \
          > /usr/local/bin/git-credential-github-token && \
        chmod 0755 /usr/local/bin/git-credential-github-token && \
        git config --system credential.https://github.com.helper \
          /usr/local/bin/git-credential-github-token

    RUN mkdir -p /work

    RUN --mount=type=secret,id=github_token \
      GITHUB_TOKEN="$(cat /run/secrets/github_token)" \
        git clone https://github.com/AllenOCTO/RegRex.git /work/RegRex

    RUN cd /work/RegRex && \
      uv sync --frozen && \
      git diff --exit-code

    WORKDIR /work/RegRex
    ```

    The trailing `git diff --exit-code` fails the build if anything in the clone
    was modified during `uv sync`. The image is only useful if its working tree
    is pristine, so it is better to find out at build time than when a job's
    `git checkout` aborts halfway through a run.

```bash
beaker secret read RR_GITHUB_TOKEN --workspace <WORKSPACE_NAME> | \
  docker build -f Dockerfile.experiment \
    --secret id=github_token,src=/dev/stdin \
    --tag rr-experiment-candidate:cuda12.8-dev-ubuntu22.04-notorch .

beaker image create \
  --name rr-experiment-candidate \
  --workspace <WORKSPACE_NAME> \
  rr-experiment-candidate:cuda12.8-dev-ubuntu22.04-notorch
```

After the candidate passes local and Beaker smoke jobs, preserve the current image and
promote the candidate. Delete the rollback only after the promoted image completes a real
workload:

```bash
beaker image rename <USERNAME>/rr-experiment rr-experiment-legacy-<YYYYMMDD>
beaker image rename <USERNAME>/rr-experiment-candidate rr-experiment

# Run a real workload with the promoted image before this step.
beaker image delete <USERNAME>/rr-experiment-legacy-<YYYYMMDD>
```

For the first migration from an image with an embedded PAT, test the rollback
startup before promotion. Run the legacy image at its installed revision: omit
`git fetch`, `git checkout`, and `uv sync` from the setup script, and launch the
workload with `uv run --no-sync` so its existing environment is used. Record
`git rev-parse HEAD` and keep the embedded PAT revoked. Injecting `GITHUB_TOKEN`
does not enable private fetches in that image because its credential helper does
not read the environment. If rollback needs another revision or dependencies,
prepare and test a known-good revision with the new credential-free image recipe
instead.

!!! warning
    Rebuilding does not remove credentials from existing images or build caches.
    When migrating from an image with an embedded PAT, replace it with a new
    read-only token in `RR_GITHUB_TOKEN` and revoke the embedded token. A legacy
    image retained for rollback must not retain a usable credential.

### Flash-attn experiment image

`rr-experiment-flash-attn` adds `flash-attn` to `rr-experiment`, enabling Borzoi's
flashzoi attention path (`model.use_flash_attention=true`). Skip it unless you need
flashzoi: `flash-attn` is compiled from source, which takes one to several hours.

The default `FLASH_ATTN_CUDA_ARCHS="80;90"` supports A100 and L40/L40S (sm_80 kernels)
and H100/H200 (sm_90 kernels). See
[supported GPUs](docker.md#optional-flash-attn-image) for other values.

`flash-attn` is tied to the exact torch build it was compiled against. Each job therefore
checks that the commit it runs locks the same torch as the image, and stops otherwise.
Rebuild both experiment images after the torch version in `uv.lock` changes on `main`.

??? note "Dockerfile.experiment-flash-attn"
    ```dockerfile
    # Build on the experiment image built from Dockerfile.experiment.
    ARG BASE_IMAGE=rr-experiment-candidate:cuda12.8-dev-ubuntu22.04-notorch
    FROM ${BASE_IMAGE}
    SHELL ["/bin/bash", "-c"]

    # GPU architectures to compile kernels for. flash-attn ignores
    # TORCH_CUDA_ARCH_LIST and accepts only 80 (A100, L40/L40S), 90 (H100/H200),
    # 100 and 120; build time grows with each one. MAX_JOBS parallel nvcc jobs with
    # NVCC_THREADS threads each need roughly MAX_JOBS * NVCC_THREADS * 5 GB of RAM.
    ARG FLASH_ATTN_CUDA_ARCHS="80;90"
    ARG MAX_JOBS="2"
    ARG NVCC_THREADS="2"
    # FLASH_ATTENTION_FORCE_BUILD skips setup.py's download of a prebuilt wheel,
    # so the kernels always match the locked torch. UV_NO_SYNC keeps `uv run`
    # from changing the environment during a job.
    ENV FLASH_ATTN_CUDA_ARCHS=${FLASH_ATTN_CUDA_ARCHS} \
        MAX_JOBS=${MAX_JOBS} \
        NVCC_THREADS=${NVCC_THREADS} \
        FLASH_ATTENTION_FORCE_BUILD=TRUE \
        UV_NO_SYNC=1

    # flash-attn silently skips unknown architecture values; fail early instead.
    RUN for arch in ${FLASH_ATTN_CUDA_ARCHS//;/ }; do \
          case "$arch" in 80|90|100|120) ;; \
            *) echo "Unsupported FLASH_ATTN_CUDA_ARCHS value '$arch'; use 80, 90, 100 and/or 120." >&2; exit 1 ;; \
          esac; \
        done

    # ninja shares the flash-attn dependency group, so `uv sync` would build
    # flash-attn before installing it; without ninja the compile runs serially
    # and ignores MAX_JOBS. Install it first.
    RUN uv pip install "ninja>=1.11.1" && \
      uv sync --frozen --inexact --group flash-attn && \
      git diff --exit-code && \
      uv run --no-sync python -c "import torch; print(torch.__version__)" \
        > /etc/regrex-flash-attn-torch && \
      so=$(uv run --no-sync python -c "import torch, flash_attn_2_cuda; print(flash_attn_2_cuda.__file__)") && \
      built=$(cuobjdump --list-elf "$so" | grep -oE 'sm_[0-9]+' | sort -u | tr '\n' ' ') && \
      echo "flash_attn_2_cuda kernels: $built" && \
      for arch in ${FLASH_ATTN_CUDA_ARCHS//;/ }; do \
        grep -qw "sm_$arch" <<<"$built" || { echo "Missing sm_$arch kernels in $so" >&2; exit 1; }; \
      done
    ```

    The last lines fail the build if the compiled extension cannot load against the
    installed torch (torch must be imported first), or lacks kernels for a requested
    architecture. `/etc/regrex-flash-attn-torch` records that torch version for the
    job-time check below.

Build `rr-experiment-candidate` first, as described above, then:

```bash
docker build -f Dockerfile.experiment-flash-attn \
  --build-arg FLASH_ATTN_CUDA_ARCHS="80;90" \
  --tag rr-experiment-flash-attn-candidate:cuda12.8-dev-ubuntu22.04-notorch .

beaker image create \
  --name rr-experiment-flash-attn-candidate \
  --workspace <WORKSPACE_NAME> \
  rr-experiment-flash-attn-candidate:cuda12.8-dev-ubuntu22.04-notorch
```

Promote it the same way as `rr-experiment`.

In tasks on this image, use this setup script instead of the one in
[step 4](#compose-and-submit-step-by-step):

```python
setup_script = """\
set -euo pipefail
cd /work/RegRex
export HYDRA_FULL_ERROR=1
export HYDRA_OUTPUT_DIR=/output

git fetch origin dev
unset GITHUB_TOKEN
git checkout --detach COMMIT_SHA
uv sync --frozen --inexact --group flash-attn

built_torch=$(cat /etc/regrex-flash-attn-torch)
locked_torch=$(uv run --no-sync python -c "import torch; print(torch.__version__)")
if [ "$locked_torch" != "$built_torch" ]; then
  echo "COMMIT_SHA locks torch $locked_torch, but flash-attn in this image was built for torch $built_torch." >&2
  echo "Use rr-experiment without flash attention, or rebuild rr-experiment-flash-attn from a commit that locks torch $locked_torch." >&2
  exit 1
fi
uv run --no-sync python -c "import flash_attn_2_cuda"

echo "Commit: $(git rev-parse HEAD)"
"""
```

Each flag avoids a specific failure:

- `--inexact`: keeps packages outside the requested groups; a plain `uv sync` removes them.
- `--group flash-attn`: keeps `flash-attn` and `ninja` in the synced set.
- `uv run --no-sync`: `UV_NO_SYNC=1` already prevents `uv run` from syncing; use
  `--no-sync` as well in commands you copy elsewhere. Never run a bare `uv sync` in these tasks.

A commit that locks a different torch passes `uv sync` and then stops at the check. The
upgraded torch is downloaded first, but `flash-attn` is never rebuilt or loaded against it.

Set `model.use_flash_attention=true` in the task command. If `flash-attn` cannot be
imported, Borzoi logs `use_flash_attention=True but flash-attn ...` and falls back to
standard attention, so check the task log for that warning.

## Verifying your setup

Walk through [Compose and submit, step by step](#compose-and-submit-step-by-step) with the image set to your own and submit the example task. Check that it runs successfully with GPU support — the task should reach the `running` state on your cluster and stream logs in the Beaker UI.

After rebuilding an image and before pushing it to Beaker, check that the working tree stays pristine across a branch switch — an experiment image is only useful if jobs can `git checkout` the branch they are meant to run:

```bash
beaker secret read RR_GITHUB_TOKEN --workspace <WORKSPACE_NAME> | \
  docker run --rm -i --entrypoint /bin/bash <IMAGE_TAG> -c '
  set -euo pipefail
  GITHUB_TOKEN="$(cat)"
  : "${GITHUB_TOKEN:?No GitHub token received on standard input}"
  export GITHUB_TOKEN
  cd /work/RegRex
  worktree_status=$(git status --porcelain)
  test -z "$worktree_status"
  git fetch origin dev
  unset GITHUB_TOKEN
  git checkout -B dev origin/dev
  uv sync --frozen
  worktree_status=$(git status --porcelain)
  test -z "$worktree_status"
  uv run --no-sync python -c "import regrex, torch; print(torch.__version__)"
'
```

For `rr-experiment-flash-attn`, also run the flash-attn kernel on a GPU, locally or in a
Beaker smoke task:

```bash
docker run --rm --gpus all <IMAGE_TAG> \
  uv run --no-sync python -c "import torch; from flash_attn import flash_attn_func; q = torch.randn(1, 128, 8, 64, device='cuda', dtype=torch.float16); print(flash_attn_func(q, q, q).shape)"
```
