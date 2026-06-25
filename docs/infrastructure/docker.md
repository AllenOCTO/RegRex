# Docker (portable GPU image)

The repository ships a general-purpose, infrastructure-agnostic GPU image as the
root-level `Dockerfile`. Build it from a checkout and run it anywhere Docker and
an NVIDIA runtime are available — a workstation with a GPU, a lab server, or any
cloud VM.

!!! info "Which image do I want?"
    This image is platform-independent and needs no credentials to build. For the
    OCTO/Beaker images (internal base image, private-repo clone with a baked-in
    PAT), see [Beaker](beaker.md).

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with BuildKit (the default in current Docker releases)
- An NVIDIA GPU on the host plus the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), which provides the `--gpus` flag
- A local checkout of the repository

## Build

From the repository root:

```bash
docker build -t enhancer-designer:latest .
```

The build:

- starts from `nvidia/cuda:12.8.0-devel-ubuntu22.04`,
- installs `uv` and pins Python to **3.12** (matching `.python-version`),
- copies your checkout in and runs `uv sync --frozen --no-dev`, so the environment matches `uv.lock` exactly.

!!! note "No GitHub token required"
    The image builds from your local checkout (`COPY`), not by cloning the repo, so there is no PAT or `--secret` to manage. The `.dockerignore` keeps your local `.venv`, caches, run outputs, and `dotenv` out of the image.

## Run

Pass `--gpus all` so the container can see the host GPUs, then run any project command with `uv run`:

```bash
# sanity check: torch sees CUDA
docker run --rm --gpus all enhancer-designer:latest \
  uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# e.g. launch training
docker run --rm --gpus all enhancer-designer:latest \
  uv run python enhancerdesigner/train.py ...
```

Mount host directories for data and outputs so results persist outside the container:

```bash
docker run --rm --gpus all \
  -v "$PWD/data:/work/enhancer-designer/data" \
  -v "$PWD/outputs:/work/enhancer-designer/outputs" \
  enhancer-designer:latest \
  uv run python enhancerdesigner/train.py ...
```

## Notes

- **Runtime only by default.** The image installs runtime dependencies only (`--no-dev`). For an image that also carries pytest/ruff/mypy, drop `--no-dev` from the `uv sync` lines in the `Dockerfile`.
- **Smaller image.** Swap the base for `nvidia/cuda:12.8.0-runtime-ubuntu22.04` if no dependency needs to compile CUDA extensions.
- **Reproducibility.** `--frozen` makes the build fail loudly if `uv.lock` is out of date with `pyproject.toml` — run `uv lock`, then rebuild.
