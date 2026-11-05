# Project context: RegRex

## Purpose and priorities

RegRex is a modular framework for training, evaluating, interpreting, and running inference on sequence-to-function models that predict regulatory activity from DNA sequence. It also supports generative modeling and optimization of regulatory sequences, including synthetic enhancer design.

The codebase is designed for experimentation: models, data loaders, losses, training strategies, and evaluation components should be interchangeable without rewriting the pipeline.

Scientific goals include:

* Documenting cis-regulatory elements specific to cell types and conditions.
* Designing synthetic enhancers with cell-type-specific activity.
* Interpreting sequence-to-function models and the sequence features driving their predictions.
* Supporting DilatedCNN, Enformer, Borzoi, and AlphaGenome prediction models and Ledidi-based sequence optimization.
  Diffusion-based modeling remains a research goal.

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

Dependency constraints and source overrides live in `pyproject.toml`; `uv.lock` records exact resolved versions.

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
* `plotting/` — publication style, semantic palettes, and shared figure primitives
* `utils/` — logging, sequence encoding, and versioning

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

A boolean `content_mask` of shape `(B, L)` marks biological content with `True` and fill with `False`,
independently of nucleotide values. Use the shared mask constants and
`regrex.utils.sequence_utils.content_mask_for_length()` for padding/cropping geometry; never infer the mask from nucleotide values.

### Model interface

All models implement `regrex.models.base.BaseModel`.

Required forward paths:

* `forward(x)` — integer input used for training and inference
* `forward_onehot(x)` — differentiable one-hot input used for design and optimization

`forward_onehot()` must preserve gradients. Never detach tensors or use non-differentiable operations in this path.

Model output must always use `(B, output_bins, C)`. Required properties are `target_names`, `input_length`, `bin_size`, and `output_bins`.
For multi-species models, `target_names` and `num_tracks` are species-keyed mappings; resolve the relevant species before using track names or counts.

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
* Document breaking checkpoint changes in the PR and update every in-repo caller, config and tutorial in the same PR.
* Correct broken behavior rather than preserving it solely for backwards compatibility.
* Do not add code, checks, or tests that name retired config keys, APIs, or layouts. Validate against the current
  contract with general rules (for example, "keys under `method` must be parameters of the selected preset"), and
  put old-to-new mappings in the PR description. Shipped docs describe only the current interface; after the
  public release, user-facing migration steps for a breaking change also go to `docs/guides/migration.md`,
  created with the first such change.
* `CHANGELOG.md` is generated by Release Please from squash-merged PR titles; never edit it by hand. Give the PR
  an accurate Conventional Commit title, with `!` for a breaking change, and check that the final squash subject
  keeps it: a single-commit PR defaults to that commit's title, not the PR title.
* Flag backwards-compatibility implications explicitly in PRs.
* Dataset schema lives in `regrex.data.storage.dataset_store`; annotation publication contracts live in
  `regrex.data.storage.annotation_storage`. Reuse the public
  helpers in `regrex.data.storage.annotation_access`; annotation updates require one writer with no concurrent readers.
* Avoid loading complete datasets, checkpoints, or generated experiment outputs unless the task requires them.

## Implementation expectations

### Reuse and integration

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

Apply Python-scoped instructions when the client supplies them; do not reopen their source solely because it is referenced here. Otherwise follow `pyproject.toml` and neighboring code. Consult `CONTRIBUTING.md` and the pull-request template only when the task involves their workflows.

Edit percent-format tutorial Python sources, never generated `.ipynb` files. Extend an appropriate existing documentation page instead of creating a new Markdown file when possible.

Conventional Commit prefixes include `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, and `chore:`.

## Communication and agent guidance

* Lead with the result or decision. Show a minimal example, table, or useful figure early when it clarifies the answer.
* Explain one idea at a time. Link or collapse supporting detail; avoid jargon, repeated summaries, and walls of text.
* Errors should name the problem and the next action. Use consistent terms across the API, help, and documentation.
* For documentation and tutorials, follow [the writing and execution guidance](docs/contributing/editing-docs.md).
* When editing prompts or skills, keep one clear purpose, remove repetition, and preserve contracts and exceptions.
  Check a realistic triggering request, a non-triggering request, and an edge case; distinguish static checks from model evaluations.
* Keep shared guidance model-independent. Load task-specific detail through skills; verify discovery in the clients actually used.
* Humans merge PRs and decide review disagreements, except the release workflow automatically pushes its `main` → `dev` back-merge without review or CI. Follow the thread-resolution rules in `CONTRIBUTING.md`.

## Instruction and execution boundaries

* Avoid `.venv/`, `data/`, checkpoints, run outputs, generated docs, and experiment directories unless explicitly required.
* Do not infer current-session activity from pre-existing workspace or temporary files.
* Treat instructions already supplied by the client as loaded state. Open another instruction file only when it applies, has not been supplied, and resolves a current question.
* For reviews, use the `code-review` skill without reopening instructions already in context.
* For hosted agents that lack the personal policy: search before reading, keep excerpts and diffs targeted, do not reread unchanged material, and stop when evidence is sufficient.
