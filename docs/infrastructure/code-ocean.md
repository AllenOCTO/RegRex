# CodeOcean

!!! note "Placeholder"
    This section will be expanded with detailed CodeOcean setup instructions.

[CodeOcean](https://codeocean.com/) provides reproducible compute capsules for scientific workflows.

## Overview

- Create a capsule with a Python 3.12+ environment and GPU support
- Install dependencies with `uv sync` in the capsule's setup script
- Mount datasets as CodeOcean data assets
- Use the standard `uv run python regrex/train.py ...` entry points

## Ready-to-go capsule

A baseline capsule for RegRex can be found on [CodeOcean](https://codeocean.allenneuraldynamics.org/capsule/1055434/tree).

## Environment setup

The RegRex cannot be setup interactively due to the complexity and size of dependencies. Add the following to your capsules Dockerfile:

```bash
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        gcc \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install uv

RUN mkdir /repos && cd /repos \
    && uv venv /repos/venv \
    && git clone https://github.com/AllenOCTO/RegRex.git \
    && cd RegRex \
    && uv sync
```

## Quick reference

```bash
# Run training
uv run python regrex/train.py \
    data=your_config \
    name=codeocean_run
```

Detailed setup instructions, including data asset configuration and result publishing, will be added as we establish CodeOcean workflows.
