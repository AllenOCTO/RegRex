# Project context: RegRex

## Purpose and priorities

RegRex is a modular framework for training, evaluating, interpreting, and running inference on sequence-to-function models that predict regulatory activity from DNA sequence. It also supports generative modeling and optimization of regulatory sequences, including synthetic enhancer design.

The codebase is designed for experimentation: models, data loaders, losses, training strategies, and evaluation components should be interchangeable without rewriting the pipeline.

Scientific goals include:

* Documenting cis-regulatory elements specific to cell types and conditions.
* Designing synthetic enhancers with cell-type-specific activity.
* Interpreting sequence-to-function models and the sequence features driving their predictions.
* Supporting multiple model families, including DilatedCNN, Enformer, Borzoi, AlphaGenome, Ledidi, and diffusion-based models.

Technical priorities:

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

## Repository map

The `regrex/` package is organized by concern:

* `models/` — architectures, Lightning wrappers, `BaseModel`, and the model registry
* `data/` — loading, preprocessing, sequence providers, and Zarr datasets
* `training/` — callbacks, schedulers, metrics, and batch utilities
* `interpretation/` — attribution, in silico mutagenesis, and variant effects
* `generating/` — sequence generation and optimization
* `evaluation/` — manifest-driven benchmarking, predictors, metrics, and reporting
* `losses/` — loss functions
* `hub/` — model hub integration and model cards
* `utils/` — logging, sequence encoding, versioning, and visualization

Entry points live under `regrex/*.py`, including `train.py`, `evaluate.py`, `inference.py`, and `generate.py`. Hydra configuration lives in `conf/`; `tests/` mirrors package structure; utilities live in `scripts/`; documentation lives in `docs/`; and percent-format tutorial sources live in `tutorials/`.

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

Authoritative constants and conversions live in `regrex.utils.sequence_encoding`. Always import and reuse them. Never hardcode or reimplement one-hot conversion; `indices_to_onehot()` is canonical.

### Tensor shape notation

Use these symbols consistently in docstrings, comments, and assertions:

* `B` — mini-batch size
* `N` — total samples or dataset rows
* `L` — sequence length; use named lengths such as `input_length` when specific
* `C` — output tracks, cell types, or cell lines
* `input_bins`, `output_bins` — write these names explicitly
* Nucleotide axis — fixed size `4`, represented by `NUM_BASES` in code

The nucleotide symbol N is sequence content and must not be used as a shape-axis abbreviation.

Canonical shapes:

* Integer sequence input: `(B, L)`
* One-hot sequence input: `(B, L, 4)`
* Channels-first one-hot input: `(B, 4, L)`
* Model output: `(B, output_bins, C)`

For other axes, use descriptive names such as `embedding_dim` or define the symbol in the docstring. Do not silently reshape, transpose, or broadcast tensors. Assert non-trivial shape invariants.

### Model interface

All models implement `regrex.models.base.BaseModel`.

Required forward paths:

* `forward(x)` — integer input used for training and inference
* `forward_onehot(x)` — differentiable one-hot input used for design and optimization

`forward_onehot()` must preserve gradients. Never detach tensors or use non-differentiable operations in this path.

Model output must always use `(B, output_bins, C)`. Required properties are `target_names`, `input_length`, `bin_size`, and `output_bins`.

### Configuration and reproducibility

Configuration is the single source of truth for experiment parameters.

* Do not introduce magic numbers in code.
* Sequence lengths, output dimensions, track counts, and bin counts belong in model configuration.
* Compose configuration through Hydra groups under `conf/`.
* New config parameters require defaults so existing YAML files remain valid.
* If a model variant differs only by configuration, add a preset rather than a class.
* Pass functions only what they need; do not pass both a full config and values already extracted from it.
* All stochastic behavior—splitting, shuffling, initialization, augmentation, and sampling—must derive from the configured experiment seed. Keep mutable runtime state explicit and instance-scoped.
* Log configuration and hyperparameters needed to reproduce experiments.

### Logging, autograd, checkpoints, and data

Use the project logger:

```python
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)
```

Never use `print`. Log error messages with `logger.error()` before raising so logs include readable source context. W&B keys use double underscores, for example `train__loss` and `eval__corr__{track_name}`.

Additional safety contracts:

* `.item()`, `.numpy()`, and `.cpu()` must not break the graph or force host transfer in forward or training-step paths. Keep them to logging or callback boundaries.
* Version checkpoints and include model architecture metadata.
* Document breaking checkpoint changes and provide migration guidance.
* Correct broken behavior rather than preserving it solely for backwards compatibility.
* Flag backwards-compatibility implications explicitly in PRs.
* Zarr datasets use asynchronous I/O; consider thread safety in loaders and writers.
* Avoid loading complete datasets, checkpoints, or generated experiment outputs unless the task requires them.

## Implementation expectations

### Scope, reuse, and integration

Make the smallest change that fully solves the requested problem.

* Name affected modules and concerns before non-trivial work.
* Inspect changed code and direct dependencies first.
* Do not expand scope without a concrete reason.
* Mention adjacent issues briefly, but do not fix them unless asked.
* Avoid unrelated refactoring.
* Prefer small, independently reviewable PRs.
* Search for existing models, losses, metrics, data utilities, and helpers before writing new ones.
* Extend or parameterize existing components instead of duplicating them.
* Integrate with `BaseModel`, Hydra, the model registry, and project logging where applicable.
* Prefer vetted library implementations for standard functionality.

Split work that spans unrelated concerns such as data, model architecture, and loss design unless their coupling is essential. Large or cross-cutting interface changes require a short design note covering the problem, proposed approach, and alternatives; align through an issue or draft PR before implementation.

### Testing

Every behavioral change requires focused tests.

* New functionality requires unit tests.
* Bug fixes require a regression test that fails before the fix.
* Test inputs and outputs rather than internal implementation details.
* Use synthetic data when possible and avoid excessive mocking.
* Use `torch.testing.assert_close()` for tensor comparisons.
* Refactors that preserve public behavior should not require unrelated test rewrites.

For interactive work, run only directly affected tests:

```bash
uv run pytest path/to/test_file.py -q --no-cov --tb=short
```

Partial-run coverage failures are not implementation failures. Full coverage belongs in CI or an explicitly requested full-suite run.

### Code style, documentation, and contributions

Python naming, type hints, docstrings, and test conventions are authoritative in `.github/instructions/python.instructions.md`. Documentation and contribution workflows are authoritative in `CONTRIBUTING.md`. Formatting and lint rules live in `pyproject.toml` and pre-commit configuration.

Edit percent-format tutorial Python sources, never generated `.ipynb` files. Extend an appropriate existing documentation page instead of creating a new Markdown file when possible.

Contribution workflow and Conventional Commits are authoritative in `CONTRIBUTING.md`. Valid prefixes include `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, and `chore:`. PR mechanics and disclosure requirements live in `.github/PULL_REQUEST_TEMPLATE.md`.

## Agent efficiency

### Code review

PR reviews must use the code-review skill, which owns review scope, finding thresholds, evidence requirements, and review-specific tool-output discipline.

### General efficiency

* Begin with the narrowest evidence that can answer the question.
* Inspect direct dependencies before broadening a search.
* Use focused tests and rely on green CI for unrelated suites.
* Avoid `.venv/`, `data/`, checkpoints, run outputs, generated docs, and experiment directories unless explicitly required.
* Do not reread unchanged source; retain a compact evidence record instead.
* Do not infer current-session activity from pre-existing workspace or temporary files.
* Stop exploration once the requested outcome is achieved and material uncertainties have been reported.
* Prefer explicit, correct failures over clever or silent fallbacks.
* Create only actionable issues. Follow [CONTRIBUTING.md](CONTRIBUTING.md): search first, verify against current `dev`, and define one scoped outcome with completion evidence.
* Keep comments, tests, and documentation concise; every line should earn its place.

Keep each complete tool result below approximately 300 lines or 6,000 tokens. Do not batch multiple substantial excerpts into one result. Store larger output under `/tmp` and return only targeted matches or summaries.

When the task changes materially, provide a concise handoff and recommend continuing in a fresh thread.
