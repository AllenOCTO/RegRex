# General-purpose GPU image for RegRex.
#
# Infrastructure-agnostic: build it from a checkout of this repo and run it
# anywhere Docker and an NVIDIA runtime are available. It is NOT tied to any
# specific compute platform -- for the OCTO/Beaker images (private-repo clone
# with a baked-in PAT) see docs/infrastructure/beaker.md.
#
# Build:
#   docker build -t regrex:latest .
#
# Run (needs the NVIDIA Container Toolkit on the host):
#   docker run --rm --gpus all regrex:latest \
#     uv run python -c "import torch; print(torch.cuda.is_available())"
#
# A lighter image is possible with the `runtime` base
# (nvidia/cuda:12.8.0-runtime-ubuntu22.04); keep `devel` if any dependency
# needs to compile CUDA extensions.
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

# System packages:
#   git            -- a few dependencies are resolved straight from git
#   curl, ca-certs -- fetch the uv installer over https
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
  && rm -rf /var/lib/apt/lists/*

# Install uv (standalone) and put it on PATH. uv also provisions the Python
# interpreter, so we don't install system Python.

RUN groupadd -g 1500 shared \
 && sed -i 's/^USERGROUPS_ENAB.*/USERGROUPS_ENAB no/' /etc/login.defs \
 && useradd -D -g 1500

ENV HOME=/regrex_user
RUN useradd -m -d $HOME regrex
USER regrex
RUN mkdir -p $HOME/.local/bin 
ENV PATH="$HOME/.local/bin:$PATH"

RUN curl -LsSf https://astral.sh/uv/0.10.7/install.sh | sh

# Pin the interpreter to match .python-version. Without this uv grabs the newest
# available Python (e.g. 3.14), for which several locked deps (h5py, pybigtools,
# pysam, ...) ship no wheels and fall back to source builds that need extra
# system libraries. On 3.12 they all install from prebuilt wheels.
ENV UV_PYTHON=3.12
RUN uv python install 3.12

WORKDIR /work/RegRex

# Install dependencies first so this layer is cached unless the manifests
# change. `--frozen` pins to uv.lock exactly; `--no-install-project` skips the
# package itself (copied below); `--no-dev` drops dev-only tooling.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# Copy the rest of the project and install the package into the same env.
COPY . .
RUN uv sync --frozen --no-dev

CMD ["/bin/bash"]
