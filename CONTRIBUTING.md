# Contributing to RegRex

Thank you for your interest in contributing! Whether you're fixing a bug, improving documentation, adding a test, or building a new feature — we appreciate it.

## Ways to contribute

- **Report bugs** — open an issue with what you did, what happened, and what you expected
- **Suggest features** — open an issue describing the use case and expected behavior
- **Improve documentation** — fix typos, clarify guides, add examples
- **Add tests** — better coverage helps everyone
- **Contribute code** — bug fixes, new models, new features

## Getting started

```bash
git clone git@github.com:AllenOCTO/RegRex.git
cd RegRex
uv sync --group dev
uv run pre-commit install
```

Make a branch from `main`:

```text
feat/new-model
fix/broken-dataloader
docs/update-training-guide
```

Run tests before pushing:

```bash
uv run pytest
uv run pre-commit run --all-files
```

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

## Commit messages

We use [Conventional Commits](https://www.conventionalcommits.org/):

```text
feat: add batch inference for protein embeddings
fix: handle empty sequences in tokenizer
refactor: simplify dataloader caching logic
docs: update API reference for v2 endpoints
test: add regression test for empty batch edge case
```

Keep the subject under 72 characters. If the "why" isn't obvious from the diff, add a body separated by a blank line. Reference issues when relevant (`fix: correct padding logic (#42)`).

## Pull requests

Every PR description should answer:

1. **What** changed?
2. **Why** this change? Link the issue if there is one.
3. If you added an entry point or trained a model, describe **how you tested it** and what convinced you the outcome is correct.
4. **Anything reviewers should watch for?** Edge cases, performance concerns, known limitations.

A few sentences is fine. An empty PR puts the burden on the reviewer.

If you notice something that needs work but is outside the scope of the current PR, open an issue instead of expanding scope.

### Before requesting review

- **Self-review your own diff** — read it as if someone else wrote it. Especially important if you relied heavily on AI-assisted coding.
- **Ask GitHub Copilot to review the PR.** It catches style issues, missing edge cases, and obvious bugs faster than a human reviewer. Treat it as a first-pass filter, not a replacement for human review.
- **Make sure CI passes.**

### PR size

Small PRs get reviewed faster and reviewed better. If a PR grows large, consider splitting it.

## Code style

- Formatting and linting are handled by **ruff** (configured in `pyproject.toml`)
- Type hints on public functions and non-trivial internal logic
- `snake_case` for functions/variables, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants
- Use the project logger (`regrex.utils.logger.setup_logger`), never `print`
- Docstrings follow [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)

## Testing

All new code should have tests. Bug fixes should include a regression test that fails before the fix and passes after.

```bash
# Run all tests
uv run pytest

# Run a specific test file
uv run pytest tests/models/test_base.py

# With coverage
uv run pytest --cov-report=html
```

Use synthetic data when possible. Avoid excessive mocking.

## Documentation

- API docs are auto-generated from docstrings by [mkdocstrings](https://mkdocstrings.github.io/)
- When you add a new public module or class, add a `:::` directive to the relevant `docs/api/*.md` page
- Tutorials are authored as `.py` scripts (percent format) and converted to notebooks — edit the `.py` file, not the `.ipynb`

Build docs locally:

```bash
uv sync --group docs
ENABLE_GIT_COMMITTERS=false uv run mkdocs build
```

See [Editing Docs](https://reimagined-lamp-kznyv6q.pages.github.io/contributing/editing-docs/) and [Development](https://reimagined-lamp-kznyv6q.pages.github.io/contributing/development/) for the full guide.

## Adding a new model

All models implement the `BaseModel` interface in `regrex/models/base.py`. The full walkthrough (implementation, config, tests, docs) is in the [development guide](https://reimagined-lamp-kznyv6q.pages.github.io/contributing/development/#adding-a-new-model).

## Questions?

If you're unsure how to approach something, open an issue or draft PR and ask. We'd rather help early than review a large surprise PR.
