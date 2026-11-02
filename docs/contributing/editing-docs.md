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
- **Show the result early.** Start from a biological or modeling question, a minimal example,
  and a visible result. Keep setup short; collapse or link advanced detail.
- **Make exploration useful.** Let readers change a parameter or selection and compare the
  outcome when that teaches the concept. Explain the difference; avoid decorative widgets.
  Keep a useful static rendering, readable labels, and a short interpretation of each figure.
- **Separate exploration from expensive execution.** State when a step launches training or
  requires downloads or a GPU. Build on the existing notebook/MkDocs workflow; a new UI
  framework is a separate design choice.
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

Output goes to `site/`. Permanent deployments execute tutorials on Beaker and publish versioned documentation from `dev`, `main`, and release tags.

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

Use a manifest `environment` mapping for explicit, bounded documentation modes.
Those values are recorded in notebook provenance, passed only to that tutorial's
kernel, and invalidate artifacts generated with different execution settings.

Tutorials classified as `cpu` or `gpu` must be portable: use deterministic
synthetic inputs, files shipped in the repository, or fixed public downloads
that disclose no local data. Manifest validation rejects absolute filesystem
path literals in executable tutorial code. Classify a tutorial as `blocked` or
`manual` until every required input has a portable source.

### Tutorial readiness inventory

The manifest status describes whether CI can execute a tutorial. Public-release
readiness also requires a clear learning goal, representative inputs, visible
expected results, bounded resource requirements, and no implicit side effects.

| Tutorial | CI status | Current value | Work required for public release |
|----------|-----------|---------------|----------------------------------|
| Dilated CNN finetuning | CPU | Self-contained finetuning API scaffold | Either replace synthetic targets with a small public biological dataset and public checkpoint, or retain the explicit scaffold label; add an evaluation figure and expected result. |
| Training Enformer from scratch | Manual | Optional recipe-specific TFRecord preparation followed by Data, Model, Training, preview/export, checkpoint reload and held-out prediction | Developed using an NVIDIA H200. Reuses a prepared store by default. Opt-in conversion needs raw human records, indexed hg38 and CPU/disk resources. Four batches teach the API, not a converged model or joint-species benchmark. |
| AlphaGenome lentiMPRA finetuning | GPU | Executes data preparation, two-stage training, checkpoint reload, held-out inference, and plotting in a bounded preview mode | Pin the human_legnet input to an immutable revision with a checksum before publication; run full mode for scientifically comparable metrics and record runtime and peak GPU memory. |
| Implement a new model | CPU | Self-contained `BaseModel` contract and gradient checks | Add a short expected-output summary; otherwise portable. |
| Inference fill strategies | GPU | Reproducible synthetic comparison with a pretrained model | Record model-download/cache requirements, expected runtime and memory, and the interpretation of the plotted differences. |
| Genomic region visualization | GPU | Exercises the complete plotting API with synthetic tracks | Keep the synthetic-data warning prominent; add a small public real-locus example when versioned public annotations are available. |
| Enformer attribution at a promoter, by cell type | GPU | Explains K562 CAGE at the HBE1 promoter with one integrated-gradients call, checks the completeness residual and annotates JASPAR 2024 motif hits; an optional ALB example and descriptive motif comparison follow. Reads checksum-pinned inputs from `s3://regrex-data/tutorial/attribution/v1/` | Needs a ~14 GB GPU and about 4 minutes; rebuild the inputs with `scripts/prepare_attribution_tutorial_data.py` and publish changed contents as a new version; the loci are chosen as clear examples, so keep motif overlap described as overlap, not factor identification, and keep the link to the LDLR page. |
| Enformer attribution against experiment: LDLR saturation mutagenesis | GPU | Compares Enformer ISM at the LDLR promoter with saturation-mutagenesis MPRA data from the same pinned inputs, followed by an optional, labelled post-hoc DNase check (track pinned by ENCODE accession) | Needs a ~24 GB GPU and about 4 minutes; keep the chosen-first result separate from the post-hoc check and report disagreements alongside agreement. |
| Marginalization analysis | GPU | Demonstrates motif and position effects using synthetic sequences | Record runtime and peak GPU memory; state which qualitative result is expected from each plot. |
| Model interpretation | GPU | Exercises embeddings and dimensionality-reduction APIs | Six synthetic sequences are not scientifically interpretable; replace them with a versioned public example dataset or label the page as an API mechanics demo. |
| Dilated CNN inference | Blocked | Real AnnData-region inference workflow | Replace the private AnnData, hg38 FASTA, and checkpoint inputs with versioned public downloads. Prefer a small licensed reference slice over downloading a whole genome; pin checksums and cache paths. |
| Dilated CNN classification finetuning | Blocked | Real multiclass finetuning workflow | Publish and version the benchmark table, document its license and schema, pin a checksum, and use a public starting checkpoint. |
| Push model to Hugging Face Hub | Manual | Model-card preview plus Hub upload | Split the credential-free card/build validation from the opt-in upload, document token scope and destination ownership, and ensure CI never pushes. |

Apply these requirements to every new or repaired tutorial:

- Store only the percent-format `.py` source; never edit or commit generated notebooks.
- Use repository data, deterministic synthetic data, or HTTPS downloads with a
  stable version, license, checksum, and cache location.
- Remove workstation, shared-filesystem, and private-bucket paths. Do not rely
  on ambient Hugging Face, W&B, GitHub, or cloud credentials.
- State prerequisites, runtime, CPU/GPU and memory needs, learning objective,
  and the expected result before expensive cells run.
- Display every important table and figure inline. Saving an artifact alone is
  insufficient; the execution pipeline also embeds supported saved images.
- Keep sample sizes small enough for documentation while preserving the
  scientific behavior being taught. Seed every stochastic operation.
- End with a concise interpretation and at least one check that would fail if
  the demonstrated behavior regresses.
- Verify links from the rendered versioned page, not only from the source file.
- Before committing tutorial changes, execute the affected workflow and inspect
  its outputs. Obtain authorization for compute or external side effects first;
  resolve unavailable inputs or agree on validation limits before committing.

Validate the manifest and convert every source:

```bash
uv run python scripts/tutorial_docs.py validate
```

Execute the portable CPU tutorials and build their rendered pages:

```bash
uv run python scripts/tutorial_docs.py execute \
  --execution cpu \
  --output-dir build/tutorials \
  --artifacts-dir build/tutorial-files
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
notebooks whose source hash is stale. Execution status stays in provenance and
validation records, not in an extra cell added to the tutorial.

### Reviewing a PR preview

The **Validate Tutorials** PR check validates the manifest, converts every
percent-format source, and builds source-only documentation. It does not execute
tutorials.

For a preview with outputs, run **Run GPU Tutorials on Beaker** with the PR
number and its current full 40-character head SHA. Keep `dry_run` enabled first.
After both environment approvals, the workflow publishes:

`https://reimagined-lamp-kznyv6q.pages.github.io/previews/pr-N/`

The preview contains outputs for every tutorial classified as `cpu` or `gpu`.
Tutorials classified as `blocked` or `manual` remain source-only. The publisher
refuses an artifact whose recorded SHA no longer matches
the PR head. Closing or merging the PR removes its preview automatically.

### Automated executed previews

`.github/workflows/tutorials-beaker.yaml` is the single canonical execution
path for runnable tutorials.

```mermaid
flowchart TB
    A["PR head<br/>percent .py sources + manifest"]
    B["Fast PR check<br/>validate + source-only docs"]
    C["Manual dispatch<br/>PR number + exact head SHA"]
    D{"tutorial-compute<br/>human approval"}
    E["Archive exact SHA<br/>temporary Beaker dataset"]
    F["Credential-free Beaker task<br/>execute CPU then GPU tutorials"]
    G["Strict MkDocs build<br/>complete static site"]
    H["14-day artifact<br/>site + notebooks + recorded SHA"]
    I{"tutorial-preview<br/>human approval"}
    J["Verify artifact SHA<br/>still equals PR head"]
    K["Browser preview<br/>/previews/pr-N/"]
    L["PR closed or merged"]
    M["Delete preview"]

    A --> B
    A --> C --> D --> E --> F --> G --> H --> I --> J --> K
    K --> L --> M
```

The trusted GitHub runner checks out the requested full commit SHA and creates a
credential-free `git archive`. It uploads that archive as a temporary Beaker
dataset mounted read-only at `/source`. The Beaker task has no GitHub or Beaker
credentials. It executes the `cpu` and `gpu` tutorial classes into one notebook
directory, builds the site, and records the source SHA in `commit-sha.txt`.

The submission script downloads the result and deletes the temporary source
dataset. The publication job preserves the result as a 14-day artifact, checks
the recorded SHA against the current PR head, and copies only the completed
static site to `gh-pages`. It explicitly requests and waits for GitHub Pages
before commenting the URL on the PR.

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

1. Create `tutorial-compute` and `tutorial-preview` environments.
2. Add required reviewers to both environments.
3. Prevent self-review and disable administrator bypass if repository policy
   permits it.
4. Store the read-only Beaker token as `BEAKER_TOKEN_TEMP`.

Run the workflow once with `dry_run` enabled to validate the Beaker v2
experiment specification without reading the secret. Run it again with
`dry_run` disabled and approve `tutorial-compute`. After Beaker succeeds,
approve `tutorial-preview` to publish the verified static site.

The result dataset contains:

| Path | Contents |
|------|----------|
| `/output/notebooks` | Executed CPU and GPU notebooks |
| `/output/site` | Complete strict MkDocs build |
| `/output/tutorial-files` | Figures and other tutorial outputs |
| `/output/commit-sha.txt` | Exact executed source revision |

PR previews are temporary review material, not production artifacts. A merged
revision must be executed from its own resulting commit SHA before its outputs
are published as production documentation.

#### Permanent and versioned documentation

Trusted pushes deploy executed documentation through
`.github/workflows/docs.yaml`. The no-approval `documentation-production`
environment permits only `main`, `dev`, and `regrex-bio-v*` tags. The same
credential-free Beaker task runs every
tutorial classified as `cpu` or `gpu`; the GitHub runner verifies the recorded
SHA before `mike` updates GitHub Pages.

| Selector entry | Source | Stability |
|----------------|--------|-----------|
| `stable` | Newest `regrex-bio-vX.Y.Z` release | Default public documentation |
| `X.Y.Z` | Matching release tag | Immutable historical release |
| `latest` | `main` | Latest merged production branch |
| `dev` | `dev` | Unstable development documentation |

All entries share the GitHub Pages access policy. Once Pages is public, `dev` is
also public; selective privacy would require separate authenticated hosting.
Material displays a non-stable warning on `dev`, `latest`, and historical
versions. PR previews remain under `/previews/pr-N/` and are removed when their
PR closes.

Relevant pushes to `main` and `dev` execute and deploy automatically at low
priority. Publishing a `regrex-bio-vX.Y.Z` release creates or updates the
immutable numbered version, moves `stable`, and points the site root at
`stable`. Manual redeployment accepts only `main`, `dev`, or an existing
`regrex-bio` release tag.

#### Testing workflow changes before merge

During development, the validation and Beaker workflows have temporary push
triggers for `feat/tutorial-docs-pipeline`. Branch pushes validate source-only
documentation and the Beaker specification without reading
`BEAKER_TOKEN_TEMP`. Remove both temporary push triggers and restore trusted
tooling checkout to `dev` before merging.
