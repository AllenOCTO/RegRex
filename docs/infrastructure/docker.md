# Docker (portable GPU image)

The repository ships a general-purpose, infrastructure-agnostic GPU image as the
root-level `Dockerfile`. Build it from a checkout and run it anywhere Docker and
an NVIDIA runtime are available — a workstation with a GPU, a lab server, or any
cloud VM.

!!! info "Which image do I want?"
    This image is platform-independent and needs no credentials to build. For the
    OCTO/Beaker images (internal base image, temporary build and runtime
    GitHub authentication), see [Beaker](beaker.md).

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with BuildKit (the default in current Docker releases)
- An NVIDIA GPU on the host plus the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), which provides the `--gpus` flag
- A local checkout of the repository

## Build

From the repository root:

```bash
docker build -t regrex:latest .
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
docker run --rm --gpus all regrex:latest \
  uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# e.g. launch training
docker run --rm --gpus all regrex:latest \
  uv run python regrex/train.py ...
```

Mount host directories for data and outputs so results persist outside the container:

```bash
docker run --rm --gpus all \
  -v "$PWD/data:/work/RegRex/data" \
  -v "$PWD/outputs:/work/RegRex/outputs" \
  regrex:latest \
  uv run python regrex/train.py ...
```

## Notes

- **Runtime only by default.** The image installs runtime dependencies only (`--no-dev`). For an image that also carries pytest/ruff/mypy, drop `--no-dev` from the `uv sync` lines in the `Dockerfile`.
- **Smaller image.** Swap the base for `nvidia/cuda:12.8.0-runtime-ubuntu22.04` if no dependency needs to compile CUDA extensions.
- **Reproducibility.** `--frozen` makes the build fail loudly if `uv.lock` is out of date with `pyproject.toml` — run `uv lock`, then rebuild.

## Optional: flash-attn image

`Dockerfile.flash-attn` extends the same base with `flash-attn`, enabling
`borzoi-pytorch`'s flashzoi attention path (`BorzoiWrapper(use_flash_attention=True)`,
see [#111](https://github.com/AllenOCTO/RegRex/issues/111)). It's a separate image
because there's no prebuilt `flash-attn` wheel compatible with this project's
unbounded `torch>=2.8.0` — Dao-AILab's wheels are ABI-pinned to a specific torch minor
version and fail with `undefined symbol` against anything else. Building from source
instead compiles against whatever torch actually resolves, at the cost of a slow build.

```bash
# Defaults target the L40S this was validated on. Override for other GPU generations,
# e.g. --build-arg TORCH_CUDA_ARCH_LIST="9.0" for H100/H200, or widen the list
# (e.g. "8.0;8.9;9.0") for an image portable across several GPU generations —
# each additional arch roughly multiplies build time.
docker build -f Dockerfile.flash-attn -t regrex:flash-attn .

docker run --rm --gpus all regrex:flash-attn \
  uv run --no-sync python -c "import torch, flash_attn; print(torch.__version__, flash_attn.__version__)"
```

The image installs `ninja` (from the same group) before building `flash-attn`.
Because `flash-attn` builds without isolation, it sees only what is already in the
venv, and without `ninja` torch compiles the kernels serially and ignores `MAX_JOBS`.
It also sets `FLASH_ATTENTION_FORCE_BUILD=TRUE` so `flash-attn`'s `setup.py` compiles
against the locked torch instead of downloading a prebuilt wheel. To build outside
Docker, follow the same order:

```bash
export FLASH_ATTENTION_FORCE_BUILD=TRUE TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=4
uv sync --group flash-attn --no-install-package flash-attn
PATH="$PWD/.venv/bin:$PATH" uv sync --group flash-attn
```

The slow part only happens once, at image build time. `flash-attn` is a normal
`uv.lock`-pinned package once built — any later
`uv sync --frozen --no-dev --group flash-attn` (e.g. in a container started from this
image, or a derived Dockerfile `FROM regrex:flash-attn`) just audits the venv against
the lockfile, sees it already satisfied, and returns in under a second. It does not
re-download or recompile.

!!! warning "Slow build"
    Compiling flash-attn's CUDA kernels typically takes 15–40+ minutes depending on
    `TORCH_CUDA_ARCH_LIST` breadth and `MAX_JOBS` parallelism (each `nvcc` job can use
    several GB of RAM — lower `MAX_JOBS` on memory-constrained builders). Skip this
    image unless you specifically need flashzoi.
