# Contributing to RegRex

Thank you for contributing to RegRex. Contributions may include bug reports, documentation, tests, model and data integrations, training or evaluation improvements, and new research capabilities.

## Before you start

For a bug or focused improvement, open an issue or draft PR early if the intended behavior is unclear. For a new interface, architecture change, or work spanning several concerns, open a design proposal early. Before implementation, agree on a short design note covering the problem, proposed approach, and important alternatives.

Keep changes small enough to review independently. Data handling, model architecture, losses, training, and evaluation are usually easier to review as separate PRs. If you find adjacent work, record it in an issue instead of expanding the current PR without discussion.

## Development setup

RegRex requires Python 3.12 or newer and uses `uv` for dependency management.

```bash
git clone git@github.com:AllenOCTO/RegRex.git
cd RegRex
uv sync --group dev
uv run pre-commit install
```

Optional extras (user-facing, pip-installable) and dependency groups (checkout-only) are defined in `pyproject.toml`; see [Optional dependencies](docs/getting-started/installation.md#optional-dependencies). Install only those required for your work, for example `uv sync --group docs` for documentation or `uv sync --extra notebooks` for tutorials.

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

Open the PR against `dev`. The `dev` ruleset allows only squash merges, so the PR title becomes the commit that lands on `dev`. Releases from `main` and the subsequent `main` → `dev` back-merge are handled by repository automation; the back-merge is the one change that lands on `dev` as a merge commit (see [Generated changelog](#generated-changelog)).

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

Start with the problem and a concrete example. Short reports are welcome; you do not
need an implementation plan, a diagnosis, or a regression test to open an issue.
Search existing issues and add evidence there when they cover the same problem.

### Choose the smallest suitable form

| Form | Use it for |
|---|---|
| **Bug report** | Something failed or produced an unexpected result. |
| **Feature or task** | Something you want to accomplish or improve. |
| **Design proposal** | Discussing how something should work before building it. |

Reporters provide the problem and an example of the behavior or result they need.
Maintainers help establish scope, acceptance criteria, and implementation work during
triage. They also assign priority and effort. Include relevant links and constraints
when known; leave optional fields empty when they do not add useful information.

For design proposals, start with a concrete workflow and a proposed approach or open
question. Consider important alternatives before implementation. Once agreement is
reached, record `Decided (@owner): <decision and main reason>` at the top and link the
follow-up issues or PRs. Close the design issue when its questions are settled and
follow-up work is linked; track delivery in that linked work.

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

- Check AI-generated claims before submitting; describe uncertain diagnoses as hypotheses.
- Include commands, configs, files/functions, runs, papers, or datasets when available.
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

Mark an intentional breaking change with `!` after the type or scope, for example `refactor(data)!: reorganize data package ownership`. Update every in-repo caller, config and tutorial in the same PR and put the old-to-new mapping in the PR description; the generated changelog names the change but does not carry the instructions. Shipped docs describe only the current interface. After the public release, a breaking change that affects users also adds its migration steps to `docs/guides/migration.md` (created with the first such change) and links them from the PR.

Keep the subject under 72 characters and make it specific. Add a body when the reason or trade-off is not clear from the diff. Individual development commits may be imperfect while work is in progress, but the final PR title must be accurate because squash merge uses it for history and release notes.

### Generated changelog

`CHANGELOG.md` is written by [Release Please](https://github.com/googleapis/release-please) (`.github/workflows/release-please.yaml`, with the sections configured in `release-please-config.json`) when a release is cut from `main`; the release files are then back-merged to `dev`. Do not edit it in a PR. A hand-written entry is not incorporated into the generated version sections; the updater keeps whatever text precedes them, so stray manual material sits above the releases and goes stale, which is why the earlier rule to put old-to-new mappings in the release notes is gone: mappings go in the PR description.

Release Please reads each squash commit on `main`. The title gives the type, scope and entry text. `!` in the title, or a `BREAKING CHANGE:` footer in the commit body, lists the entry under breaking changes; the footer text becomes the note, and with `!` alone the title is used. With this repository's merge settings the squash title defaults to the PR title (the commit title when the PR has a single commit) and the body to the list of the PR's commit messages, not the PR description, so a footer written only in the PR description is not picked up. Two separate fixes exist. Editing the title and body in the squash dialog when merging changes the commit recorded in Git, and Release Please reads that. Putting a Conventional Commit message between `BEGIN_COMMIT_OVERRIDE` and `END_COMMIT_OVERRIDE` lines in the PR description changes only what Release Please parses for the changelog; the recorded squash commit is unchanged, so prefer the squash dialog when the commit message itself should be right.

Releases keep `main` and `dev` sharing history. `dev` reaches `main` through a merge-commit PR, so Release Please reads each `dev` squash commit. The `dev` ruleset allows only squash merges, and normal PRs require review. After a release, the workflow opens a `release-back-merge/<tag>` PR into `dev` as a record, and the release app, which has "Always" bypass of the `dev` ruleset, immediately pushes a merge commit of the release tag to `dev`, bypassing review and CI; GitHub then marks the PR merged. If the PR stays open, the automatic merge failed: resolve any conflicts on its branch, temporarily allow merge commits in the `dev` ruleset, merge with **Create a merge commit**, never squash, and restore squash-only. A squash copies the release files without `main`'s history, so the next `dev` → `main` PR can conflict on `CHANGELOG.md` and `regrex/__init__.py` or merge `uv.lock` incorrectly. The `Release history` check reports whether a PR branch contains `main` when it runs; if it fails, merge `main` into that branch with a merge commit.

## Pull requests

Use `.github/PULL_REQUEST_TEMPLATE.md`. Start with a human-written summary: two short
sentences (three maximum) explaining why the work was needed and what it changes for
a user or maintainer. Write this yourself rather than asking an agent to draft it.
Agents preparing a draft PR should leave this section clearly marked as awaiting the
author's summary until the author provides it.

Describe what was tested and the result, including relevant checks that could not be
run. Add change details only when the summary and diff need explanation. Add reviewer
notes for compatibility or migration, important trade-offs, known limitations, deferred
work, or prerequisite PRs and merge order. Delete unused optional sections.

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

CI runs one of three suites:

| Suite | When CI runs it | Command |
|---|---|---|
| `fast`: excludes `slow`, `integration` and `heavy`, no coverage | Every push to a PR into `dev` | `uv run pytest tests/ -m "not slow and not integration and not heavy" --no-cov` |
| `all-cpu`: every test a CPU runner can run, all but `heavy` | Once when a PR is opened ready for review or marked ready; every push to a PR into `main`; every push to `dev` and `main` | `uv run pytest tests/` |
| `gpu-heavy`: the whole suite on a two-GPU Beaker job, `heavy` tests included | Nightly on `dev` (`gpu-tests-beaker.yaml`); by hand with `gh workflow run gpu-tests-beaker.yaml -f ref=<branch>` | `uv run pytest tests/ -m "not heavy"`, then `uv run pytest tests/ -m heavy --run-heavy` |

New lightweight tests enter `fast` automatically. Profile test execution and fixture setup
before marking expensive tests `slow`; mark individual cases or parameters where a module
also contains lightweight checks. Distributed launches, fresh-process training and costly
real-model passes belong in `all-cpu`, which still runs slow tests with coverage.

To run the `all-cpu` suite again after late pushes to a ready PR, convert it to draft and mark it ready again (`gh pr ready --undo <number> && gh pr ready <number>`). `gh workflow run tests.yaml --ref <branch> -f suite=all-cpu` also works; its results appear on the branch's latest commit. Neither hosted suite runs tests marked `heavy` (see [Training acceptance tests](docs/contributing/training-acceptance.md#resource-opt-in-heavy-tests)).

The `gpu-heavy` suite is the only CI run of `heavy`, CUDA-only and TFRecord tests. `scripts/submit_beaker_workload.py gpu-tests` submits it to Beaker (`ai1/RegRex-CI`, two GPUs on `ai1/octo.ai-aws-g6e`), waits, and writes the passed, skipped and failed counts of both passes, the GPU type and the wall time to the run's step summary; the JUnit reports are uploaded as a run artifact. There, the training-run and acceptance fits use the GPU with `bf16-mixed` precision instead of the CPU fp32 pins they keep on hosted runners. Before pytest, `scripts/check_gpu_preflight.py` must allocate on both GPUs from the same environment and find NCCL, so a job whose CUDA setup is broken fails instead of skipping its GPU tests. The check fails on any failed test or missing report. A skipped test there was not run: read the listed skip reasons before treating a green run as coverage of a GPU path.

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
- Tutorials use Jupytext percent-format `.py` files as their source of truth. Edit the `.py` source, not the generated `.ipynb`, and regenerate the notebook with `uv run jupytext --to notebook tutorials/<section>/my_tutorial.py` when required.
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

Use the [issue forms described above](#opening-issues) to report a problem or propose work. Include relevant version and environment details when known.

If you are unsure how to structure a contribution, open an issue or draft PR early. Early alignment is preferable to reviewing a large change built on a different assumption.
