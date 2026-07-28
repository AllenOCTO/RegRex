# Editing the documentation

!!! tip "TL;DR"
    ```bash
    uv sync --group docs
    uv run mkdocs serve
    # Open http://localhost:8000
    ```

## Setup

```bash
uv sync --group docs
```

## Local preview

```bash
uv run mkdocs serve
```

Opens a live-reloading server at `http://localhost:8000`. Edit markdown files and changes appear immediately.

## Documentation structure

```console
docs/
├── index.md                     # Landing page
├── getting-started/
│   ├── installation.md          # Install guide
│   └── quick-start.md           # Config system, available models
├── guides/
│   ├── training.md              # Training from scratch
│   ├── finetuning.md            # Pretrained model finetuning
│   ├── inference.md             # Loading models, making predictions
│   ├── generation.md            # Ledidi sequence design
│   └── data-preparation/        # Data prep guides (single/multi-species)
├── contributing/
│   ├── development.md           # Dev setup, adding models, PR workflow
│   └── editing-docs.md          # This page
├── infrastructure/
│   └── index.md                 # Beaker, CodeOcean setup
└── api/                         # Auto-generated API reference
    ├── data.md
    ├── models.md
    ├── training.md
    ├── generating.md
    └── utils.md
```

## Writing guidelines

- **TLDR first.** Every page should start with a `!!! tip "TL;DR"` admonition showing the most common command or pattern.
- **Short and correct.** No filler. Say it once, say it right.
- **Code over prose.** Runnable examples are better than paragraphs of explanation.
- **Tables for options.** Use tables for parameter lists, not bullet lists.
- **Link to docstrings.** API docs are auto-generated from docstrings via `mkdocstrings`. Keep docstrings as the source of truth.

## API reference pages

API pages use `mkdocstrings` directives to pull documentation from Python docstrings:

```markdown
::: regrex.models.base.BaseModel
    options:
      show_source: true
```

When you update a docstring in the Python source, the API docs update automatically on rebuild.

## Adding a new page

1. Create the `.md` file in the appropriate directory
2. Add it to the `nav` section in `mkdocs.yml`
3. Preview locally with `uv run mkdocs serve`

## Building for deployment

```bash
uv run mkdocs build
```

Output goes to `site/`. The GitHub Pages deployment is configured to build from the `main` branch.

## MkDocs extensions in use

| Extension | Purpose |
|-----------|---------|
| `admonition` | Note, warning, tip boxes |
| `pymdownx.tabbed` | Tabbed content (`=== "Tab"`) |
| `pymdownx.superfences` | Fenced code blocks, mermaid diagrams |
| `pymdownx.snippets` | Include file content |
| `mkdocstrings` | Auto-generate API docs from docstrings |
| `git-revision-date-localized` | "Last updated" timestamps |

## Tutorials

Tutorials in `tutorials/` are maintained only as Jupytext percent-format `.py`
scripts. Generated `.ipynb` files and their outputs are build artifacts and
must not be committed.

Add every tutorial to `tutorials/manifest.yaml`. The manifest records whether
the tutorial can run on a CPU, requires a GPU, is blocked on non-public data, or
has external side effects that require manual execution.

Validate the manifest and convert every source:

```bash
uv run python scripts/tutorial_docs.py validate
```

Execute the portable CPU tutorials and build their rendered pages:

```bash
uv run python scripts/tutorial_docs.py execute \
  --execution cpu \
  --output-dir build/tutorials
uv run python scripts/tutorial_docs.py prepare \
  --executed-dir build/tutorials
ENABLE_GIT_COMMITTERS=false uv run mkdocs build --strict
```

For a fast source-only documentation preview:

```bash
uv run python scripts/tutorial_docs.py prepare
ENABLE_GIT_COMMITTERS=false uv run mkdocs serve
```

The generated notebooks in `docs/generated/tutorials/` record the SHA-256 hash
of their percent-format source. The documentation build rejects executed
notebooks whose source hash is stale.
