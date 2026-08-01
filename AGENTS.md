# Project context: RegRex

## What this is

RegRex is a modular framework for training, evaluating, interpreting, and running inference on sequence-to-function models that predict regulatory activity from DNA sequence. It also supports generative modeling and optimization of regulatory sequences, including synthetic enhancer design.

The codebase is designed for experimentation: models, data loaders, losses, training strategies, and evaluation components should be interchangeable without rewriting the pipeline.

Scientific goals include:

* Documenting cis-regulatory elements specific to cell types and conditions.
* Designing synthetic enhancers with cell-type-specific activity.
* Interpreting sequence-to-function models and the sequence features driving their predictions.
* Supporting multiple model families, including DilatedCNN, Enformer, Borzoi, AlphaGenome, Ledidi, and diffusion-based models.

## Technical priorities

* **Modularity:** Components should be independently replaceable and composable.
* **Reproducibility:** Every experiment must be reproducible from configuration.
* **Benchmarking:** Architectures, training strategies, and evaluation approaches should be easy to compare.
* **Extensibility:** New functionality should integrate with existing interfaces rather than create parallel one-off systems.

## Stack

* Python >=3.12
* PyTorch and PyTorch Lightning
* Hydra for configuration
* W&B for experiment tracking
* pytest, pytest-cov, and pytest-xdist
* uv for environments and dependencies
* ruff and pylint for linting
* mypy for type checking
* MkDocs Material for documentation
* pre-commit for CI hooks

Versions are pinned in `pyproject.toml`.

Key ML dependencies include:

* `enformer-pytorch`
* `borzoi-pytorch`
* `alphagenome-pytorch`
* `ledidi`
* `tangermeme`
* `tfmindi`

## Repository structure

The `regrex/` package is organized by concern:

* `models/` — architectures, Lightning wrappers, `BaseModel`, and model registry
* `data/` — loading, preprocessing, sequence providers, and Zarr datasets
* `training/` — callbacks, schedulers, metrics, and batch utilities
* `interpretation/` — attribution, in silico mutagenesis, and variant effects
* `generating/` — sequence generation and optimization
* `evaluation/` — manifest-driven benchmarking, predictors, metrics, and reporting
* `losses/` — loss functions
* `hub/` — model hub integration and model cards
* `utils/` — logging, sequence encoding, versioning, and visualization

Entry-point scripts live under `regrex/*.py`, including:

* `train.py`
* `evaluate.py`
* `inference.py`
* `generate.py`

Other important directories:

* `conf/` — Hydra configuration groups
* `tests/` — mirrors the package structure
* `scripts/` — utility scripts
* `docs/` — MkDocs documentation
* `tutorials/` — percent-format notebook sources

Use the repository tree for file-level details. Keep this overview high-level so it does not drift.

## Non-negotiable technical contracts

### Sequence encoding

The canonical integer encoding is:

* A = 0
* C = 1
* G = 2
* T = 3
* N = 4
* Padding = -1

Canonical one-hot behavior:

* N → `[0, 0, 0, 0]`
* Padding → `[0.25, 0.25, 0.25, 0.25]`

Authoritative constants and conversions live in `regrex.utils.sequence_encoding`.

Always import and reuse them. Never hardcode or reimplement one-hot conversion. `indices_to_onehot()` is the canonical conversion.

### Tensor shape notation

Use these symbols consistently in docstrings, comments, and assertions:

* `B` — mini-batch size
* `N` — total samples or dataset rows
* `L` — sequence length
* `C` — output tracks, cell types, or cell lines
* `input_bins`, `output_bins` — write these names explicitly
* Nucleotide axis — fixed size `4`, represented by `NUM_BASES` in code

The nucleotide symbol N is sequence content and must not be used as a shape-axis abbreviation.

Canonical shapes:

* Integer sequence input: `(B, L)`
* One-hot sequence input: `(B, L, 4)`
* Channels-first one-hot input: `(B, 4, L)`
* Model output: `(B, output_bins, C)`

For other axes, use descriptive names such as `embedding_dim` or define the symbol in the docstring.

Do not silently reshape, transpose, or broadcast tensors. Assert non-trivial shape invariants.

### Model interface

All models implement `regrex.models.base.BaseModel`.

Required forward paths:

* `forward(x)` — integer input used for training and inference
* `forward_onehot(x)` — differentiable one-hot input used for design and optimization

`forward_onehot()` must preserve gradients. Never detach tensors or use non-differentiable operations in this path.

Model output must always use the canonical shape `(B, output_bins, C)`.

Required properties:

* `target_names`
* `input_length`
* `bin_size`
* `output_bins`

### Configuration

Configuration is the single source of truth for experiment parameters.

* Do not introduce magic numbers in code.
* Model-specific sequence lengths, output dimensions, track counts, and bin counts belong in model configuration.
* Compose configuration through Hydra groups under `conf/`.
* New config parameters must have defaults so existing YAML files remain valid.
* If a model variant differs only by configuration, add a config preset rather than a new class.
* Pass functions only what they need. Do not pass both a full config and values already extracted from it.

### Logging and tracking

Use the project logger:

```python
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)
```

Never use `print`.

Before raising an exception, log the message with `logger.error()` so logs include readable source context.

Use:

* `info` for progress
* `warning` for recoverable conditions
* `debug` for temporary diagnostics

Remove temporary diagnostics before merging.

W&B keys use double underscores to separate groups:

```text
train__loss
eval__corr__{track_name}
```

### Training and checkpoint safety

* Version checkpoints and include model architecture metadata.
* Breaking checkpoint changes are acceptable when correcting broken behavior, but must be documented with migration guidance.
* `.item()`, `.numpy()`, and `.cpu()` must not appear in forward or training-step paths unless strictly used outside differentiable computation.
* Do not preserve broken behavior solely for backwards compatibility.
* Flag backwards-compatibility implications explicitly in PRs.

### Data loading

Zarr datasets use asynchronous I/O. Be careful with thread safety when adding custom loaders or writers.

Avoid loading complete datasets, checkpoints, generated outputs, or experiment directories unless the task explicitly requires them.

## Implementation expectations

### Scope

Make the smallest change that fully solves the requested problem.

* Name the modules and concerns affected before non-trivial work.
* Inspect changed code and direct dependencies first.
* Do not expand scope without a concrete reason.
* Mention adjacent issues briefly, but do not fix them unless asked.
* Avoid unrelated refactoring.
* Prefer small, independently reviewable PRs.

If a change spans unrelated concerns such as data, model architecture, and loss design, split it unless the coupling is essential.

Large or cross-cutting interface changes require a short design note covering:

* Problem
* Proposed approach
* Alternatives considered

Use `needs-design` and align through an issue or draft PR before implementation. See `CONTRIBUTING.md`.

### Reuse and integration

Search before writing.

* Reuse existing models, losses, metrics, data utilities, and helpers.
* Extend or parameterize existing implementations instead of duplicating them.
* Integrate new functionality with `BaseModel`, Hydra composition, the model registry, and project logging.
* Do not leave disconnected classes, duplicate utilities, or one-off code paths.
* Prefer vetted library implementations for standard functionality.
* Add dependencies only when they provide clear value, and state that value briefly.

### Code style

Python conventions are defined in:

```text
.github/instructions/python.instructions.md
```

That file is the source of truth for Python naming, type hints, and docstrings.

Formatting and linting rules live in `pyproject.toml` and pre-commit configuration.

General expectations:

* Correctness over cleverness.
* Explicit behavior over implicit behavior.
* Fail loudly rather than silently falling back.
* Never swallow exceptions.
* Avoid broad `except Exception` unless the exception is re-raised with meaningful context.
* Use named constants and configuration instead of magic numbers.
* Follow existing repository patterns.
* Keep interfaces narrow and testable.

### Testing

Every behavioral change requires focused tests.

* New functionality requires unit tests.
* Bug fixes require a regression test that fails before the fix.
* Test inputs and outputs rather than internal implementation details.
* Use synthetic data when possible.
* Avoid excessive mocking.
* Use `torch.testing.assert_close()` for tensor comparisons.
* Keep tests short and focused.
* Refactors that preserve public behavior should not require rewriting unrelated tests.

For interactive work, run only the directly affected tests:

```bash
uv run pytest path/to/test_file.py -q --no-cov --tb=short
```

Coverage failures from partial test runs are not implementation failures. Full coverage belongs in CI or full-suite runs.

### Documentation

Use concise Google-style docstrings for public functions and classes.

* Start with a one-sentence summary.
* Include Args and Returns only when non-obvious.
* Comments should explain why, not restate what the code does.
* Prefer executable examples, diagrams, and visualizations over redundant prose.
* Do not create a new Markdown file when an appropriate existing page can be extended.
* API documentation is generated through mkdocstrings.

Tutorials are percent-format Python scripts converted to notebooks. Edit the Python source, never the generated `.ipynb`.

Documentation should allow a new user to run inference within minutes.

## Commands

### Environment

```bash
uv sync
uv sync --group dev
uv run pre-commit install
```

### Testing

```bash
uv run pytest
uv run pytest -n 16 --dist=loadscope
uv run pytest tests/models/
uv run pytest path/to/test_file.py -q --no-cov --tb=short
```

## Linting and formatting

```bash
uv run pre-commit run --all-files
uv run ruff check .
uv run ruff format .
```

### Training and inference

```bash
uv run python regrex/train.py
uv run python regrex/train.py --config-name config_finetune
uv run python regrex/evaluate.py
uv run python regrex/inference.py
uv run python regrex/generate.py
```

Available fine-tuning presets include:

* `config_finetune_borzoi`
* `config_finetune_alphagenome`
* `config_finetune_dilated_cnn`

Hydra override example:

```bash
uv run python regrex/train.py \
  data=single_species_toy \
  trainer.max_epochs=5
```

### Documentation

```bash
uv sync --group docs
ENABLE_GIT_COMMITTERS=false uv run mkdocs build
ENABLE_GIT_COMMITTERS=false uv run mkdocs serve
```

## Review and agent efficiency

### Review behavior

PR reviews are diff-first.

* Begin with PR metadata, ancestry, changed files, diff stat, and CI status.
* Inspect changed lines and direct dependencies before searching elsewhere.
* Analyze a stacked PR’s shared base once and reuse those conclusions.
* Default to blocking and high-confidence findings.
* Do not perform repository-wide exploration unless a concrete unresolved question requires it.
* Use focused tests and trust green CI for unrelated suites.
* Do not launch specialist agents or broad multi-agent review unless explicitly requested.
* Do not treat pre-existing files under `/tmp` or the repository as evidence of actions performed in the current session.

Detailed review checks live in:

```text
.github/instructions/code-review.instructions.md
```

The PR checklist lives in:

```text
.github/PULL_REQUEST_TEMPLATE.md
```

When opening or updating a PR:

* Complete the scope and reuse checklist.
* Flag backwards compatibility explicitly.
* Request Copilot review where appropriate.
* Disclose AI or agent tools used.

Use Conventional Commits:

```text
feat:
fix:
refactor:
chore:
test:
```

Avoid `docs:` since it conflicts with the documentation generator.  Keep the subject under 72 characters. Add a body only when the rationale is not clear from the diff.

### Tool-output discipline

Avoid placing unnecessary raw output into model context.

* Never emit an entire large source file when targeted symbols or excerpts suffice.
* Download large external files to `/tmp`, then inspect them with `rg -n -C` or narrow `sed` ranges.
* Default to no more than approximately 200 lines from one file per tool call.
* Redirect verbose command output to a temporary file and inspect only failures, matches, and summaries.
* Do not reread unchanged source. Maintain a compact evidence table instead.
* Stop exploration once the user’s question can be answered confidently.

Avoid scanning these paths unless explicitly required:

```text
.venv/
data/
wandb/
hydraruns/
checkpoints/
site/
htmlcov/
.ipynb_checkpoints/
```

Likewise avoid loading:

```text
*.ckpt
*.safetensors
*.zarr/
```

### Task boundaries

When work changes substantially—for example, from PR review to architecture planning, parity analysis, roadmap design, or experiment scheduling—produce a concise handoff and start a fresh thread.

Use advanced reasoning models for architecture, scientific correctness, subtle integration behavior, and final review. Use cheaper models or direct tools for mechanical evidence gathering such as:

* PR metadata
* CI status
* File inventories
* Symbol extraction
* Configuration extraction
* Dataset row counts
* Focused test execution
