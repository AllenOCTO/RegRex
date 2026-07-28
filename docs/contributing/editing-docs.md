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

Tutorials classified as `cpu` or `gpu` must be portable: use deterministic
synthetic inputs, files shipped in the repository, or fixed public downloads
that disclose no local data. Manifest validation rejects absolute filesystem
path literals in executable tutorial code. Classify a tutorial as `blocked` or
`manual` until every required input has a portable source.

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

### Reviewing a PR preview

The **Validate Tutorials** PR check executes every tutorial classified as `cpu`
and uploads both `build/tutorials/` and the complete rendered `site/`. Open the
check summary and follow its direct artifact link. After downloading and
unzipping the artifact, preview it with:

```bash
python -m http.server 8000 --directory site
```

Open `http://localhost:8000/` and select the tutorial from the navigation. GPU
tutorials show source only until a maintainer runs the approved Beaker workflow
for the PR commit SHA. Tutorials classified as `blocked` or `manual` always show
an explicit non-executed notice.

For a browser-accessible preview, run **Publish Tutorial Preview** with the
successful **Validate Tutorials** workflow run ID and `preview_name=pr-N`.
The trusted publisher copies only the completed static artifact to
`https://reimagined-lamp-kznyv6q.pages.github.io/previews/pr-N/`; it does not
execute tutorial code with write credentials. Run the same workflow with
`operation=delete` when review is complete. Production documentation deployment
may also remove temporary previews when it refreshes the `gh-pages` branch.

### Automated GPU previews

GPU tutorial previews are submitted by
`.github/workflows/tutorials-beaker.yaml`. The workflow separates trusted
submission code from the tutorial commit being executed.

```mermaid
flowchart TB
    A["PR commit<br/>percent .py sources + manifest"]

    subgraph GHA["GitHub Actions"]
        B["CPU validation<br/>execute CPU tutorials + strict docs build"]
        C["Manual GPU dispatch<br/>full 40-character SHA"]
        D{"tutorial-compute<br/>human approval"}
        E["Trusted submission tooling<br/>BEAKER_TOKEN_TEMP available here only"]
        F["Archive exact SHA<br/>upload temporary source dataset"]
        K["14-day preview artifact"]
        L{"tutorial-preview<br/>human approval"}
    end

    subgraph BEAKER["Beaker: low-priority L40"]
        G["Read-only /source mount<br/>no GitHub or Beaker credentials"]
        H["Execute GPU tutorials<br/>build MkDocs site"]
        I["ResultSpec: /output<br/>notebooks/ · site/ · tutorial-files/ · commit-sha.txt"]
    end

    A --> B --> K
    A --> C --> D
    D -->|approved| E --> F --> G --> H --> I --> K
    K --> L
    L -->|publish static files only| M["Browser preview<br/>/previews/pr-N/"]
```

The trusted GitHub runner checks out the requested full commit SHA and creates a
credential-free `git archive`. It uploads that archive as a temporary Beaker
dataset and mounts it read-only at `/source`. The task records the SHA in
`commit-sha.txt`, and the submission script deletes the source dataset after
downloading the results. This ensures the code that runs is exactly the version
reviewed in the PR without putting a GitHub token in the image or remote
workload. A read-only token must not be exposed to tutorial code because it can
still read the complete internal repository.

The workflow currently uses:

| Setting | Value |
|---------|-------|
| Organization | `ai1` |
| Workspace | `ai1/RegRex-CI` |
| Budget | `ai1/octo.ai` |
| Image | `ai1-fab/cuda12.8-dev-ubuntu22.04-notorch` |
| Cluster | `ai1/octo.ai-aws-g6e` |
| GPU | 1 L40 |
| Priority | Low |

The `ai1-fab/cuda12.8-dev-ubuntu22.04-notorch` image must contain `tar`, `uv`,
and a CUDA runtime. It must not contain GitHub, Hugging Face, W&B, or Beaker
credentials.

#### GitHub configuration

1. Create a `tutorial-compute` environment.
2. Add the maintainers who can authorize GPU spending as required reviewers.
3. Prevent self-review and disable administrator bypass if repository policy
   permits it.
4. Store the Beaker user token as the environment or repository secret
   `BEAKER_TOKEN_TEMP`.

Run **Run GPU Tutorials on Beaker** from the Actions tab with the full
40-character commit SHA. Keep `dry_run` enabled first. The dry run constructs the
Beaker v2 experiment specification at low priority with the pinned client and
does not read the Beaker secret.

After reviewing the specification, run it again with `dry_run` disabled and
approve the `tutorial-compute` environment. The execution job checks out the
submission script from `dev`, packages the requested commit, and uses
`BEAKER_TOKEN_TEMP` only to upload that source dataset and submit the job.
The Beaker task declares `/output` as its result path. Executed notebooks are
written to `/output/notebooks`, the rendered site to `/output/site`, and files
created by tutorials to `/output/tutorial-files`. The workflow downloads that
result dataset and uploads it as a GitHub artifact for 14 days.

#### Testing workflow changes before merge

During development, both tutorial workflows have a temporary push trigger for
`feat/tutorial-docs-pipeline`. The ordinary workflow executes CPU tutorials and
builds the site. The Beaker workflow performs only a dry run on branch pushes,
so feature-branch workflow code never receives `BEAKER_TOKEN_TEMP`. Remove both
temporary push triggers before merging into `dev`.
