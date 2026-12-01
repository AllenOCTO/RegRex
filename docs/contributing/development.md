# Development

!!! tip "TL;DR"
    ```bash
    uv sync --group dev
    uv run pre-commit install
    uv run pytest
    ```

## Setup

```bash
git clone git@github.com:AllenOCTO/RegRex.git
cd RegRex
uv sync --group dev
uv run pre-commit install
```

## Running tests

Tests must pass before merging any PR.

```bash
# Run all tests
uv run pytest

# Run specific test file
uv run pytest tests/models/test_base.py

# With coverage report
uv run pytest --cov-report=html
```

Coverage threshold is set to 55% in `pyproject.toml`. Every new function or bug fix should include tests.

Tests marked `heavy` build full-width models or download pretrained weights and run only with
`--run-heavy`. [Training acceptance tests](training-acceptance.md) describes that opt-in, the
training and finetuning acceptance cases and their resource requirements.

## Pre-commit hooks

Pre-commit runs automatically on `git commit`. You can also run manually:

```bash
# Run on all files
uv run pre-commit run --all-files

# Run on specific files
uv run pre-commit run --files regrex/models/my_model.py

# Update hook versions
uv run pre-commit autoupdate
```

What gets checked:

| Hook | Purpose |
|------|---------|
| **ruff** | Code formatting and linting (auto-fix) |
| **trailing-whitespace** | Remove trailing whitespace |
| **end-of-file-fixer** | Ensure files end with newline |
| **check-yaml** | Validate YAML syntax |
| **uv-lock** | Keep `uv.lock` in sync with `pyproject.toml` |
| **markdownlint** | Consistent markdown formatting |

Mypy type checking runs in CI but can also be run locally:

```bash
uv run mypy .
```

## Commits & PRs

**Commit messages** — use [Conventional Commits](https://www.conventionalcommits.org/):

```text
feat: add new model architecture
fix: handle broken padding
refactor: simplify dataloader caching logic
docs: update API reference for v2 endpoints
```

Keep the subject line under 72 characters. If the "why" isn't obvious from the diff, add a body separated by a blank line.

We use squash-merge, and Release Please generates `CHANGELOG.md` from the squash commits on `main`, so the **PR title** is what matters — individual commit messages don't need to follow the convention strictly. Never edit `CHANGELOG.md` by hand. Check the squash subject in the merge dialog: a single-commit PR defaults to the commit's title, not the PR title. For a breaking change, add `!` to the title (and make sure it survives the squash) and describe the old-to-new mapping in the PR; [CONTRIBUTING.md](https://github.com/AllenOCTO/RegRex/blob/main/CONTRIBUTING.md#generated-changelog) explains how the squash commit and its footers are read.

| Prefix | Version bump | Example |
|--------|-------------|---------|
| `feat:` | minor | `feat: add Borzoi model support` |
| `fix:` | patch | `fix: handle N bases in encoding` |
| `docs:` | none (appears in changelog) | `docs: update API reference` |
| `chore:` | none | `chore: update dependencies` |
| `feat!:` or `BREAKING CHANGE:` | major (minor while < 1.0) | `feat!: new checkpoint format` |

**Pull Requests** — every PR description should answer:

1. **What** changed?
2. **Why** this change? Link the issue if there is one.
3. If you added an entry point, provide a command to run it. If you trained a model or tested code, describe how and what convinced you the outcome is correct; integration tests do not cover every workflow, so manual verification matters.
4. **Anything reviewers should watch for?** Edge cases, performance concerns, known limitations.

If you notice something that needs work but is outside the scope of the current PR, create an issue to log it instead of expanding scope.

A few-sentence description is fine, but an empty PR puts the burden on the reviewer.

**Before requesting review:**

- Self-review your own diff first — read it as if someone else wrote it. This is especially important if you relied heavily on AI-assisted coding.
- Ask GitHub Copilot to review the PR. It catches style issues, missing edge cases, and obvious bugs faster than a human reviewer. Treat it as a first-pass filter, not a replacement for human review.
- Make sure CI passes.

**PR size** — keep PRs small. Small PRs get reviewed faster and reviewed better. If a PR grows large, consider splitting it.

## Code style

- Follow `pyproject.toml` — ruff handles formatting and linting
- Type hints on public functions and non-trivial internal logic
- `snake_case` for functions/variables, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants
- Use the project logger (`regrex.utils.logger.setup_logger`), never `print`
- Concise docstrings, Google style

## Adding a new model

All models must implement the `BaseModel` interface defined in `regrex/models/base.py`.

### Step 1: Implement the model

Create `regrex/models/my_model.py`:

```python
"""My custom sequence-to-function model."""

import torch
import torch.nn as nn

from regrex.models.base import BaseModel
from regrex.utils.sequence_encoding import indices_to_onehot


class MyModel(BaseModel):
    """
    My custom model.

    Parameters
    ----------
    target_names : list[str]
        Output track names.
    input_length : int
        Expected input sequence length.
    """

    def __init__(self, target_names: list[str], input_length: int = 1000):
        super().__init__()
        self._target_names = target_names
        self._input_length = input_length
        # ... build layers ...

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._input_length

    @property
    def bin_size(self) -> int:
        return 1  # or actual bin size

    @property
    def output_bins(self) -> int:
        return 1  # or actual number of output bins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with integer-encoded input (B, L)."""
        x_onehot = indices_to_onehot(x)  # (B, L, 4)
        return self.forward_onehot(x_onehot)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """Forward pass with one-hot input (B, L, 4). Must be differentiable."""
        # ... model forward logic ...
        # Return shape: (B, output_bins, num_tracks)
        pass
```

### Step 2: Create a factory function

Add to the same file:

```python
def create_my_model(target_names: list[str], input_length: int = 1000, **kwargs) -> MyModel:
    """Factory function for Hydra instantiation."""
    return MyModel(target_names=target_names, input_length=input_length, **kwargs)
```

### Step 3: Create a config

Create `conf/model/my_model.yaml`:

```yaml
_target_: regrex.models.my_model.create_my_model
input_length: 1000
# target_names is passed automatically from the data module
```

### Step 4: Use it

```bash
uv run python regrex/train.py model=my_model data=your_data name=test
```

### Step 4b: Register in the model zoo (optional, recommended)

If you want your model to be loadable via `load_model("...")`, add a loader
descriptor to `conf/checkpoint/` and a zoo name for it to
`conf/checkpoint/zoo/aliases.yaml`. A Lightning `.ckpt` (as produced by
`push_to_hub`) uses `_load_checkpoint_source` with a HuggingFace repo ID or
`s3://` URI, which is never resolved as a local path; its architecture is
auto-detected from the checkpoint:

```yaml
# conf/checkpoint/my_model.yaml
_target_: regrex.models.checkpoint_utils._load_checkpoint_source
path: "s3://your-bucket/path/to/checkpoint.ckpt"
```

```yaml
# conf/checkpoint/zoo/aliases.yaml
my-model-name:
  checkpoint: my_model
  description: "Short model summary"
```

Weights in HuggingFace's native layout (Enformer, Borzoi) use
`regrex.models.checkpoint_utils.load_model_from_pretrained` with
`source: huggingface` instead; see `conf/checkpoint/enformer_official.yaml`.
`load_model()` supplies device, mode, cache and authentication arguments at call
time, so descriptors never set them. The same descriptor can be selected for
finetuning with `checkpoint@finetuning.pretrained_model=my_model`.

### Required interface

| Method/Property | Type | Description |
|-----------------|------|-------------|
| `forward(x)` | method | Integer input `(B, L)` → predictions `(B, bins, tracks)` |
| `forward_onehot(x, species)` | method | One-hot input `(B, L, 4)` → predictions. **Must preserve gradients.** |
| `target_names` | property | `list[str]` of output track names |
| `input_length` | property | `int`, expected input length in bp |
| `bin_size` | property | `int`, bp per output bin (1 for GAP models) |
| `output_bins` | property | `int`, number of output bins (1 for GAP models) |

The base class also provides `predict_on_design()` for free, which handles padding short sequences and extracting design-region predictions. This is used by the generation pipeline.

For a complete, runnable walkthrough of all these steps see `tutorials/custom_model/implement_new_model.py`.

### Step 5: Write tests

Create `tests/models/test_my_model.py` with at minimum:

- Forward pass produces correct output shape
- `forward_onehot` preserves gradients
- Properties return expected values
- Factory function works

### Step 6: Update docs

- Add or update usage examples in the relevant guide pages
- Document model-specific shape constraints in docstrings
- If model zoo registration is added, update user-facing model list references
- Add API reference directives (see [Updating API docs](#updating-api-docs) below)

## PR workflow

1. Create a feature branch from `dev` (pull requests target `dev`):

    ```text
    feat/new-model
    fix/broken-dataloader
    docs/update-training-guide
    refactor/simplify-dataloader
    ```

2. Make changes, write tests
3. Run `uv run pytest` — all tests must pass
4. Run `uv run pre-commit run --all-files` — all checks must pass
5. Push and create a PR
6. Get a review before merging

## Updating API docs

API reference is auto-generated from docstrings by [mkdocstrings](https://mkdocstrings.github.io/). When you add a new public module, class, or function, add a `:::` directive to the corresponding page in `docs/api/`:

```markdown
::: regrex.models.my_model.MyModel
    options:
      show_source: true
```

Existing API pages:

| Page | Covers |
|------|--------|
| `docs/api/data.md` | DataModule, datasets, sequence providers |
| `docs/api/models.md` | BaseModel, architectures, Lightning modules |
| `docs/api/training.md` | Callbacks, schedulers, metrics, batch utilities |
| `docs/api/generating.md` | SequenceGenerator, oracle, design utilities |
| `docs/api/interpretation.md` | Attribution methods, embeddings, interpretation utilities |
| `docs/api/utils.md` | Encoding, logging, track/sequence utilities |

If a new module doesn't fit any existing page, create a new `docs/api/<module>.md` file and add it to the `nav` section in `mkdocs.yml`.

CI runs `mkdocs build --strict` on every PR — broken or missing references will fail the build.

## Dependency groups

When adding dependencies, add them to the appropriate group in `pyproject.toml`:

| Group | What goes here |
|-------|---------------|
| `[project.dependencies]` | Core runtime dependencies |
| `[dependency-groups.dev]` | Testing, linting, type checking tools |
| `[dependency-groups.notebooks]` | Jupyter and notebook tools |
| `[dependency-groups.docs]` | Documentation build tools |
| `[dependency-groups.flash-attn]` | Flash attention (special install) |
| `[dependency-groups.crested]` | CREsted + TensorFlow |

Heavy dependencies (GPU-specific builds, optional frameworks) should go in separate groups to keep the core install fast.

## Sequence encoding conventions

All tensor-manipulating code must follow the encoding defined in `regrex.utils.sequence_encoding`:

| Representation | A | C | G | T | N | Padding |
|---------------|---|---|---|---|---|---------|
| Integer | 0 | 1 | 2 | 3 | 4 | -1 |
| One-hot | `[1,0,0,0]` | `[0,1,0,0]` | `[0,0,1,0]` | `[0,0,0,1]` | `[0,0,0,0]` | `[.25,.25,.25,.25]` |

Key functions: `seq_to_indices()`, `indices_to_onehot()`, `seq_to_one_hot_torch()`.

## Centre-crop and centre-pad conventions

Every window centred on another window uses the geometry in `regrex.utils.crop_geometry`;
do not write `// 2` crop or pad arithmetic inline.

- A crop of `n` positions from `L` keeps the half-open span `[(L - n) // 2, (L - n) // 2 + n)`.
  For an odd difference the extra position is dropped at the **end**: `16 -> 7` keeps `[4, 11)`.
- A pad of `n` positions into `L` places the content at the same span, so the extra fill
  position is at the end as well. Crop and pad are exact inverses.
- Model outputs are cropped on the **bin grid** and converted to base pairs afterwards
  (`center_crop_bins_to_bp`). For a 2048 bp input, 128 bp bins and 7 output bins the
  predicted span starts at bp 512 (bins `[4, 11)`), not at `(2048 - 896) / 2 = 576`.
- An input span (for example an inserted design) maps to output bins by translating its
  recorded input position through that crop (`output_bins_covering_span`), never by
  re-centring it in the output.
- Crops are strict: they never pad, and pads never truncate. An impossible request raises.
- Dataset windows (`zarr_build`, `tfr_to_zarr`, `adjust_sequence_to_length`) are never shifted
  at a chromosome boundary; the overhang is recorded as padding (`clip_window_to_chromosome`)
  so stored coordinates and masks stay anchored on the requested region. Inference windows
  fetched by `GenomicData` are the documented exception: they are shifted inside the
  chromosome to keep real flanking sequence, and the fetched origin is recorded in
  `metadata()` as `window_start`/`window_end` so crops and extraction still map positions.
  Keep both policies explicit; do not unify them.

Key functions: `center_crop_bounds()`, `center_pad_offsets()`, `centered_window_start()`,
`center_crop_bins_to_bp()`, `output_bins_covering_span()`. Models crop their binned output
with `regrex.models.output_crop.ExactOutputCrop`, which exposes the upstream mutable
`target_length` attribute.

Point-anchored windows (a variant or a motif insertion site placed at index
`input_length // 2`) are a different contract and keep their own arithmetic.
