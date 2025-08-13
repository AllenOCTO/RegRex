# Enhancer Designer

Codebase for the project to design enhancer sequence, and continuously improve modelling with the experimental validation using lab-in-the-loop approach.


In this project we will use hydra for configuration to allow for modularity and easy experimentation with different model architectures and hyperparameters. We will also use [`uv`](https://docs.astral.sh/uv/) for environment management and reproducibility.

## Installing the environment

Make sure you have `uv` installed following the instructions in the [uv documentation](https://docs.astral.sh/uv/).

For example, on a Unix-based system, you can run:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the project repository:

```bash
git clone git@github.com:AllenOCTO/EnhancerDesigner.git
# or:
# git clone https://github.com/AllenOCTO/EnhancerDesigner.git
cd EnhancerDesigner
```

Then install dependencies:

```bash
uv sync
```
