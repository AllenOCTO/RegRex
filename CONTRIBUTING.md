# Contributing to RegRex

Thank you for contributing to RegRex. Contributions may include bug reports, documentation, tests, model and data integrations, training or evaluation improvements, and new research capabilities.

## Before you start

For a bug or focused improvement, open an issue or draft PR early if the intended behavior is unclear. For a new interface, architecture change, or work spanning several concerns, first write a short design note covering the problem, proposed approach, and important alternatives.

Keep changes small enough to review independently. Data handling, model architecture, losses, training, and evaluation are usually easier to review as separate PRs. If you find adjacent work, record it in an issue instead of expanding the current PR without discussion.

## Development setup

RegRex requires Python 3.12 or newer and uses `uv` for dependency management.

```bash
git clone git@github.com:AllenOCTO/RegRex.git
cd RegRex
uv sync --group dev
uv run pre-commit install
```

Optional dependency groups are defined in `pyproject.toml`. Install only those required for your work, for example `uv sync --group docs` for documentation or `uv sync --group notebooks` for tutorials.

## Branch and pull-request workflow

Normal development targets `dev`; `main` is the release branch. Do not base ordinary feature or bug-fix work on `main`.

```bash
git switch dev
git pull --ff-only
git switch -c feat/short-description
```

Use a short `<type>/<description>` branch name, for example:

```text
feat/new-model
fix/broken-dataloader
refactor/simplify-checkpoint-loading
```

Open the PR against `dev`. The repository squash-merges normal PRs, so the PR title becomes the commit that lands on `dev`. Releases from `main` and the subsequent `main` → `dev` back-merge are handled by repository automation.

### Stacked pull requests

When changes depend on one another, each PR should target its immediate prerequisite branch so reviewers see only that PR's work:

```text
dev
└── PR A
    └── PR B
        └── PR C
```

Explain the stack and merge order in each PR description. After a prerequisite merges, retarget the next PR to `dev`. A stacked PR should remain focused and independently understandable even when it cannot merge before its parent.

## Opening issues

Issues are the queue for work we may prioritize and execute, not a place to save empty
ideas. Before opening one, search open and closed issues and check the current `dev`
branch. Add evidence to an existing issue when it already represents the same outcome.

Open an issue when you have at least one of the following:

- Incorrect behavior in a supported workflow.
- A concrete user, engineering, or scientific outcome worth scheduling.
- A specific design decision that blocks planned work.

Do not open an empty placeholder, copy a review comment without explaining its impact,
or propose “investigate X” without stating the decision or evidence that would complete
the investigation.

### Choose the smallest suitable form

| Form | Use it for |
|---|---|
| **Bug report** | Existing supported behavior is incorrect. |
| **Work proposal** | One feature, maintenance task, documentation item, integration, or experiment with a known outcome. |
| **Design decision** | An unresolved interface, architecture, or scientific-method choice blocks implementation. |

Every issue must explain the need, define one scoped outcome, state when it is done, and
link relevant evidence or existing work. Maintainers assign priority and effort during
triage; reporters should describe impact and constraints instead of guessing labels.

Use consistent, searchable titles such as:

```text
bug(data): preserve target coordinates near chromosome boundaries
feat(inference): export predictions as BigWig
docs(tutorials): add an executable generation example
experiment(parity): reproduce published Borzoi performance
design(models): define the custom-head adapter contract
```

### Parents, subissues, and duplicates

- Create a parent issue only when one outcome requires multiple independently closable
  deliverables. Use GitHub's formal subissues rather than copying a second checklist.
- A subissue owns its detailed scope, acceptance criteria, and implementation discussion.
  Close a completed subissue even while its parent remains open.
- Keep the parent open until all required subissues are closed or explicitly removed or
  reparented. Use related links—not parentage—for optional or adjacent work.
- When two issues request the same outcome, move unique evidence to one canonical issue
  and close the duplicate. A duplicate is not a subissue.
- PRs should normally close the leaf issue and reference the parent as `Part of #N`.

### Human and LLM-assisted reports

The submitter remains responsible for the issue, including an LLM-generated draft:

- Verify claims against the current repository; do not file speculative diagnoses as fact.
- Cite commands, configs, files/functions, runs, papers, or datasets that support the claim.
- Separate observed facts, interpretation, and proposed changes.
- Prefer one actionable issue over a broad inventory of loosely related work.
- Do not invent severity, effort, publication priority, or `agent-friendly` status.

## Commit messages and PR titles

Use [Conventional Commits](https://www.conventionalcommits.org/) for commits and PR titles:

| Prefix | Use | Example |
| --- | --- | --- |
| `feat:` | New user-facing capability | `feat: add AlphaGenome MPRA adapter` |
| `fix:` | Correct incorrect behavior | `fix: preserve gradients in one-hot inference` |
| `refactor:` | Internal change without behavior change | `refactor: share checkpoint loading logic` |
| `docs:` | Documentation only | `docs: clarify fine-tuning workflow` |
| `test:` | Tests only | `test: cover variable-length pooling` |
| `chore:` | Maintenance, dependencies, or automation | `chore: update pre-commit hooks` |

Use `!` or a `BREAKING CHANGE:` footer for an intentional breaking change, and document migration steps when checkpoints, configuration, or public interfaces are affected.

Keep the subject under 72 characters and make it specific. Add a body when the reason or trade-off is not clear from the diff. Individual development commits may be imperfect while work is in progress, but the final PR title must be accurate because squash merge uses it for history and release notes.

## Pull requests

Use `.github/PULL_REQUEST_TEMPLATE.md`. Every PR should explain:

1. What changed.
2. Why the change is needed, with a linked issue when applicable.
3. How it was tested and what evidence supports correctness.
4. Edge cases, performance concerns, compatibility implications, and intentionally deferred work.

Also:

- Keep the PR focused and self-review the complete diff.
- Search for existing implementations before adding a new model, loss, metric, data utility, or helper.
- Integrate through existing interfaces and configuration rather than adding disconnected one-off paths.
- Request a GitHub Copilot review as an initial automated pass, then obtain human review.
- After pushing a fix or requested addition that fully addresses a review comment, reply `Applied in <sha>`
  (or `Fixed`/`Added in <sha>`) and resolve the thread.
- If an agent pushes back, applies only part of a request, asks a question, or offers clarification, it must leave
  the thread open for a human decision. Agents never resolve disagreements or merge PRs. Passing CI is not a resolution.
- Agent-authored GitHub posts start with one accurate model-and-agent attribution line, for example
  `🤖 **Opus 5.5 (Claude Code):**`. Use it once per post, with no footer; omit it from local files and commit messages.
- Disclose AI or coding-agent assistance and what it was used for.
- Flag backwards-compatibility and checkpoint implications explicitly.

## Testing

Every behavioral change requires focused tests. A bug fix requires a regression test that fails before the fix; new functionality requires tests of its public behavior. Prefer synthetic data, minimal mocking, and `torch.testing.assert_close()` for tensor comparisons.

During development, run the narrowest relevant test target without enforcing repository-wide coverage:

```bash
uv run pytest path/to/test_file.py -q --no-cov --tb=short
```

Run the PR-equivalent quick suite when broader validation is warranted:

```bash
uv run pytest tests/ -m "not slow and not integration" --cov-fail-under=0
```

The full suite includes tests marked `slow` and `integration` and runs when changes land on `main`:

```bash
uv run pytest tests/
```

Partial test runs do not exercise the whole package, so an overall coverage-threshold failure from a partial run is not evidence that the changed code failed. Add `@pytest.mark.slow` to expensive tests and `@pytest.mark.integration` to tests requiring external resources.

## Code quality checks

Python conventions are defined in `.github/instructions/python.instructions.md`; formatter, linter, type-checker, and test settings are authoritative in `pyproject.toml` and `.pre-commit-config.yaml`.

Before requesting review, run checks appropriate to the files you changed. Before merge, the required CI checks must pass.

```bash
uv run pre-commit run --all-files
uv run mypy .
```

Pre-commit runs Ruff formatting and linting, standard file checks, lock-file validation, Markdown/YAML checks, and notebook cleaning. Do not manually work around tool configuration; update the authoritative configuration if a rule genuinely needs to change.

## Documentation

Update user-facing documentation whenever behavior, configuration, an entry point, or a public interface changes. Extend an appropriate existing page where possible.

- API documentation is generated from docstrings with mkdocstrings. Add a `:::` directive to the appropriate `docs/api/*.md` page for new public APIs.
- Tutorials use Jupytext percent-format `.py` files as their source of truth. Edit the `.py` source, not the generated `.ipynb`, and regenerate the notebook with `uv run jupytext --to notebook tutorials/my_tutorial.py` when required.
- Add a new Markdown page only when the material does not fit an existing page, and register it in `mkdocs.yml`.

Build documentation as CI does:

```bash
uv sync --group docs
ENABLE_GIT_COMMITTERS=false uv run mkdocs build --strict
```

See [Editing docs](docs/contributing/editing-docs.md) and the [development guide](docs/contributing/development.md) for more detail.

## Adding models and dependencies

All models implement `regrex.models.base.BaseModel`, including differentiable `forward_onehot()`, and return the canonical `(B, output_bins, C)` shape. Register new models through the existing model registry and Hydra configuration structure. If a variant differs only by configuration, add a preset rather than a new class. The [development guide](docs/contributing/development.md#adding-a-new-model) contains the implementation checklist.

Add dependencies to the narrowest appropriate group in `pyproject.toml`:

- Runtime requirements belong in `[project.dependencies]`.
- Test, lint, and typing tools belong in the `dev` group.
- Documentation and notebook tools belong in their corresponding groups.
- Heavy or platform-specific integrations belong in optional groups.

Commit the resulting `pyproject.toml` and `uv.lock` changes together, and explain why a new dependency is justified.

## Reporting bugs and asking questions

Before opening an issue, check whether one already exists. Include the command or minimal code that reproduces the problem, the actual and expected behavior, relevant configuration, and environment details such as OS, Python version, accelerator, and package or checkpoint version.

If you are unsure how to structure a contribution, open an issue or draft PR early. Early alignment is preferable to reviewing a large change built on a different assumption.
