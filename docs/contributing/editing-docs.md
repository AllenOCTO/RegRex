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
::: enhancerdesigner.models.base.BaseModel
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

Tutorials in `tutorials/` are maintained as Jupytext percent-format `.py` scripts and mirrored to `.ipynb` notebooks.

The `.py` file is the source of truth in git because notebook JSON outputs can crowd diffs and make review harder.

When you edit a tutorial, keep both files synchronized:

1. If you edit the `.py` file, regenerate the notebook.
2. If you edit the `.ipynb` file, sync changes back to `.py` before committing.

Convert script to notebook:

```bash
uv run jupytext --to notebook tutorials/my_tutorial.py
```

Sync notebook back to script:

```bash
uv run jupytext --to py:percent tutorials/my_tutorial.ipynb
```
