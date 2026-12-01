# CodeOcean

!!! note "Scope"
    This page covers capsule and environment setup. It does not document data asset
    configuration or result publishing.

[CodeOcean](https://codeocean.com/) provides reproducible compute capsules for scientific workflows.

## Overview

- Create a capsule with a Python 3.12+ environment and GPU support
- Install dependencies with `uv sync` in the capsule's setup script
- Mount datasets as CodeOcean data assets
- Use the standard `uv run python regrex/train.py ...` entry points

## Ready-to-go capsule

Allen Institute users can start from a baseline RegRex capsule on the
[internal CodeOcean instance](https://codeocean.allenneuraldynamics.org/capsule/1055434/tree)
(Allen Institute internal only). Everyone else can build a capsule from the setup below.

## Environment setup

RegRex cannot be set up interactively because of the complexity and size of its dependencies. Add the following to your capsule's Dockerfile:

```dockerfile
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        gcc \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install uv

# Pin the interpreter to match .python-version.
ENV UV_PYTHON=3.12
RUN uv python install 3.12

RUN mkdir /repos && cd /repos \
    && git clone https://github.com/AllenOCTO/RegRex.git \
    && cd RegRex \
    && uv sync --frozen
```

Run the commands below from `/repos/RegRex`.

## Quick reference

```bash
# Run training
uv run python regrex/train.py \
    data=your_config \
    name=codeocean_run
```
