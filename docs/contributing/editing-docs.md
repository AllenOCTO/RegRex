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

## RegRex visual identity and comics

The [Rex logo](../assets/regrex-logo.png) is the primary reference for character
identity and color. The site uses warm paper, Rex green, and near-black ink;
purple is a restrained model/analysis accent in illustrations, never a dominant
interface color. Keep the name explanation visible on the homepage:
**RegRex = regulatory regex, nature’s own regular expression.** Explain that this
is an analogy: regulatory activity also depends on context and interactions.

| Role | Approximate color |
| --- | --- |
| Paper background | `#FCEDCD` |
| Light open space | `#FFF8EA` |
| Ink and outlines | `#090B0A` |
| Rex main green | `#4B8028` |
| Rex shadow green | `#315133` |
| Rex highlight green | `#5F8442` |
| Lab coat | `#FBE7BC` |
| Coat shadow and quiet borders | `#D8C698` |

Visual consistency with the logo matters more than exact hex values. Use the
DNA guitar's yellow/blue A–T and green/red G–C pairings only as small accents,
always accompanied by sequence letters or a legend. Sample the source asset if
exact DNA or purple accent colors are needed; do not invent canonical hex values.
These colors define the artwork. The interface uses quieter ivory surfaces and
sage accents so large areas of color do not compete with the text or illustrations.
Theme tokens live in `docs/stylesheets/extra.css`; the dark theme uses dark earthy
surfaces and pale text. Keep body text, links, controls, code, and focus indicators
legible in both themes. The “On this page” menu marks the active section with bold
text, a subtle background, and a vertical line, including when readers scroll.
Keep section headings nested under the current page in the navigation. After
editing the stylesheet, update its `?v=` value in `mkdocs.yml` to the first 12
characters from `sha256sum docs/stylesheets/extra.css`; this prevents browsers
from reusing an older stylesheet at the preview URL.

The homepage name and tagline use a locally served **Press Start 2P** font.
The unmodified font and its SIL Open Font License are bundled under
`docs/assets/fonts/`, from [Google Fonts revision `e06fe11c`](https://github.com/google/fonts/tree/e06fe11c39051bddaef73ec338a9d1c8175723f1/ofl/pressstart2p).
This is a website-only font; body text, navigation, code, and plots retain their
existing typography. In dark mode, the header logo uses the same cream backing
as the large homepage logo.

### Current illustration placements

Rex poses appear in two places: the hero at the top of each section landing page,
and beside guide prose. Both use descriptive alt text; the in-page figures add an
editable caption. Reuse `regrex-guide-intro` / `regrex-pose` for a figure beside
prose, and `regrex-hero regrex-hero--section` for a section hero. Dark mode adds a
cream backing so the ink outlines remain visible. Keep Rex beside documentation
prose, outside code blocks, scientific plots, and Python APIs.

There are five poses and six sections, so each pose carries a section hero and the
one guide it was drawn for. Pick the pose whose meaning fits the section; the logo
stands in where none does.

| Section hero | Asset | Why this pose |
| --- | --- | --- |
| [Getting Started](../getting-started/index.md) | [Rex tuning a model](../assets/rex-tune-matched.png) | Setting an environment up before anything runs. |
| [Tutorials](../tutorials/index.md) | [Held-out Rex](../assets/rex-held-out-matched.png) | Every tutorial declares real data or synthetic; the pose separates the two. |
| [Guides](../guides/index.md) | [Rex with pointer](../assets/rex-guide-matched.png) | Being shown the way through a workflow. |
| [Infrastructure](../infrastructure/index.md) | [Rex comparing results](../assets/rex-compare-matched.png) | Equal attention to each platform, with no recommended winner. |
| [Contributing](../contributing/index.md) | [Edit Rex](../assets/rex-edit-matched.png) | Making a deliberate change to the project. |
| [API Reference](../api/index.md) | [RegRex logo](../assets/regrex-logo.png) | No pose fits a symbol index, so the package's own mark stands in. |

| In-page figure | Asset | Purpose |
| --- | --- | --- |
| [Quick Start](../getting-started/quick-start.md) — before Configuration system | [Rex with pointer](../assets/rex-guide-matched.png) | Introduce real-data tutorials, W&B setup, and the path into configuration. |
| [Evaluation](../guides/evaluation.md) — before Quick Start | [Rex comparing results](../assets/rex-compare-matched.png) | Reinforce comparison on shared held-out data without implying a winner. |
| [Finetuning](../guides/finetuning.md#how-finetuning-works) — How finetuning works | [Rex tuning a model](../assets/rex-tune-matched.png) | Illustrate adaptation of pretrained weights without claiming better performance. |
| [Data preparation](../guides/data-preparation/overview.md#data-splits) — Data Splits | [Held-out Rex](../assets/rex-held-out-matched.png) | Separate test data from fitting and model selection. |
| [Sequence generation](../guides/generation.md#how-generation-works) — How generation works | [Edit Rex](../assets/rex-edit-matched.png) | Connect sequence edits to predictions while retaining the need for experiments. |

Guide, Compare, and Tune retain the supplied original transparent PNGs. The two
`*-display.png` additions are unmodified, reduced, palette-quantized copies from
[commit `7dd1b3bb`](https://github.com/AllenOCTO/RegRex/commit/7dd1b3bbb5adac1c667a37e411ccb0e8e9b91735)
in #603: `regrex/plotting/assets/rex_held_out.png` (340 × 320) and
`regrex/plotting/assets/rex_edit.png` (332 × 320). Their original drawings were not
available in this checkout. These copies are display assets, not editable source
artwork; preserve any originals under `docs/assets/` if they become available.
Only the two PNGs are reused from #603. Review and Samples are not used; the
existing logo already supplies the guitar pose.

### Matching the logo’s green

Pages use `*-matched.png` display derivatives; keep the original files above.
The canonical logo remains unchanged. Each pose’s main-green anchor is mapped
exactly to the logo’s `#4B8028`, with proportional channel scaling retaining the
shading. This changes only green pixels, preserving dimensions, transparency,
near-black outlines, coats, and other colored details.

| Source asset | Main-green anchor |
| --- | --- |
| [rex-guide.png](../assets/rex-guide.png) | `#529B2A` |
| [rex-compare.png](../assets/rex-compare.png) | `#54A232` |
| [rex-tune.png](../assets/rex-tune.png) | `#5B9430` |
| [rex-held-out-display.png](../assets/rex-held-out-display.png) | `#438524` |
| [rex-edit-display.png](../assets/rex-edit-display.png) | `#54A32E` |

To reproduce the remap, start from the retained source, never from a matched
copy. Select pixels with alpha greater than zero, `G >= 64`, `100G >= 115R`, and
`100G >= 135B`; retain every other pixel unchanged. The anchor is the most common
selected RGB value among pixels with alpha at least 240. Scale each selected
channel by its target/anchor ratio, round to the nearest integer (half up), and clamp to
0–255. Keep the alpha channel unchanged and save losslessly without resizing or
palette quantization. Verify that dimensions, every alpha value, and all
unselected pixels match the source exactly before replacing a display derivative.

### Recurring comic universe

Use a playful, welcoming, hand-drawn scientific comic: warm paper, thick and
slightly imperfect near-black contours, thinner internal details, rounded chunky
forms, flat fills, modest shading, and subtle paper texture. Avoid sleek vector
art, 3D, photorealism, glossy gradients, neon colors, pure white backgrounds,
pixel-art conversion, and clutter. One panel explains one technical idea; humor
and physical metaphors must clarify actual behavior.

| Character | Identity and role |
| --- | --- |
| Professor Rex | The logo's green T. rex: broad friendly face, black sunglasses, cream lab coat, short arms, sturdy body, and long tail. Explains and guides. The DNA guitar is an optional identity cue and must not obscure the science. |
| Gym Rex | The same Rex without a coat, celebrating a demonstrated successful outcome; never implies an unverified performance gain. |
| Nervous Rex | The same Rex, worried or puzzled by a question or problem; keep sympathetic. |
| Bug | Small, round, expressive purple software bug, visually distinct from data, chromosome, or parameter characters. |

Science objects may have simple faces when useful, but keep accurate labels and
do not anthropomorphize everything. Favor concise speech bubbles, arrows,
clipboards, yellow placards, wrenches, shields, and small sparkles only when they
explain the topic. Short comic labels may use uppercase hand lettering;
scientific terms need readable type and identifiers such as `train_chroms` need
monospace. Avoid paragraphs, tiny code, unrelated science icons, meme templates,
and random cast redesigns.

### Documentation story: from DNA patterns to testable designs

The audience is biologists who use Python but are new to regulatory sequence
models. Keep a connected DNA strip, cell-type symbols, Rex, and consistent drawing
language across six self-contained panels in this fixed order:

| Panel | Visual action | Scientific meaning |
| --- | --- | --- |
| 1. Ask | A scientist brings sequences and cell-type measurements; curious Rex holds the DNA guitar. | “What makes this sequence active here?” Introduce the question, not an answer. |
| 2. Predict | DNA enters a selected model; named cell-type activity tracks emerge. | Outputs are predictions, depend on the selected model and cell type, and are not measured data. |
| 3. Learn | Rex pairs sequences with measured activities; held-out examples stay behind a separate boundary. | No held-out data enters fitting or selection unless the workflow explicitly permits it. Never depict test measurements feeding training. |
| 4. Interpret | Original and edited sequences differ at a clearly marked position and lead to comparable predictions. | Change only the specified bases. A change in prediction or attribution is not experimental proof or a causal claim. |
| 5. Compare | Two named models face the same held-out dataset, with matching plot axes, units, and scales. | Compare a common evaluation setup; identify metrics in editable text or clear labels. |
| 6. Design and test | Candidate sequences show predicted target and off-target activity beside a baseline, then move toward a separate experimental bench. | Keep target and off-target quantities separate and scales consistent. Predicted specificity motivates testing; the experimental outcome remains unknown. No “validated enhancer” stamp. |

Distinguish measurements from predictions with markers, line styles, and a legend;
keep cell type and track identity explicit. Never encode meaning only by color.
If numerical parity matters, show exact matching values or a verification meter,
not a vague impression of closeness. Do not invent implementation details,
performance claims, or scientific results.

### Artwork delivery and acceptance

- Deliver **six separate source illustrations**, with consistent aspect ratio,
  framing, visual weight, and safe margins. A contact sheet is for review only.
- Desktop may use two columns or illustrations beside explanatory text. Mobile
  stacks one per row in order 1–6, without cropping the key action. Test readability
  at the smallest intended mobile size; move tiny plot labels into page text.
- Keep captions, headings, scientific terms, track names, and precise claims as
  editable HTML outside the artwork. Place verified API examples alongside panels;
  never bake code into an image.
- Provide concise alt text per panel and a complete plain-text transcript of the
  action and scientific meaning. The page must make sense without the images.
- Render actual scientific plots deterministically from verified data, then place
  them alongside or within illustrations. Image generation must not invent exact
  values, axes, or curves.
- Before acceptance, check Rex's identity, warm palette, hand-inked contours,
  one readable idea per panel, split boundaries, data flow, prediction/measurement
  distinctions, fair comparisons, and absence of unearned validation claims.

Other formats share this language: a **single-panel PR cartoon** uses 16:9, one
central metaphor, optional BEFORE/AFTER, a few short labels, and one or two Rex
characters. A **TL;DR infographic** uses 16:9 and two to four conceptual zones with
Professor Rex guiding. Use character-free diagrams only when explicitly requested
for a cleaner comic variant.

Resolve visual references in order: supplied logo or character sheet, this style
guide, current technical task, then finished cartoons as inspiration only.
Accuracy and readability govern every metaphor.

## API reference pages

Every documented symbol gets its own page under `/api/reference/`, built from the
source docstrings. You do not write those pages: `scripts/gen_api_pages.py` generates
them during the build, along with the summary tables that link to them. They are
deliberately left out of `nav`: the sidebar lists the module pages, and the tables
are how you reach a symbol.

What you edit is the **curated list** of what is public. Each module page in
`docs/api/` keeps its prose and declares its symbols in an autosummary marker, so a
symbol is listed next to the explanation it belongs to:

```markdown
## Base interface

All models implement `BaseModel`.

<!-- autosummary:
regrex.models.base.BaseModel
regrex.models.model_zoo.load_model
-->
```

At build time the marker becomes a two-column table of symbol name and docstring
summary, each row linking to that symbol's page. A trailing `.*` expands to every
public class and function in a module, which keeps modules whose whole surface is
public short:

```markdown
<!-- autosummary:
regrex.utils.sequence_encoding.*
-->
```

Three consequences worth knowing:

- **The marker is the public API.** A symbol nobody lists gets no page and no table
  row; it is still importable and readable in source. Adding a public function means
  adding one line to the relevant `docs/api/*.md`.
- **Names shorten themselves.** A symbol re-exported at the package root is listed as
  `regrex.Data` rather than `regrex.api.data.Data`, so the table shows the import
  readers should actually write.
- **Docstring style is detected per symbol.** The global style is Google. The
  generator overrides it to NumPy for the symbols whose docstrings use underlined
  section headers, because a mismatched parser silently renders the whole parameter
  block as one run-on paragraph instead of a field list. Prefer Google style
  (`Args:`) in new code so the override is not needed.

`mkdocs serve` watches `regrex/` and the generator, so editing a docstring reloads the
preview.

## Adding a new page

1. Create the `.md` file in the appropriate directory
2. Add it to the `nav` section in `mkdocs.yml`
3. Tag the interface it uses under `extra.interface_badges.pages`
4. Preview locally with `uv run mkdocs serve`

## Interface badges

Sidebar entries carry a small badge saying which interface the page drives RegRex
through, so a reader scanning the navigation can tell a configuration workflow from
a Python one before opening anything.

| Badge | Meaning |
| --- | --- |
| `Hydra` | The page uses Hydra configuration or a Hydra CLI entry point |
| `API` | The page uses the Python API |

Tag pages in `mkdocs.yml`, keyed by the path MkDocs reads them from. A page may carry
both badges, and an untagged page simply has none:

```yaml
extra:
  interface_badges:
    pages:
      guides/training.md: [hydra]
      generated/tutorials/train_enformer.ipynb: [hydra, api]
```

Tag by what the page's own examples actually run, not by what it mentions in passing:
a guide that links to a Python tutorial but only shows CLI commands is `hydra` alone.
`docs/javascripts/nav-badges.js` reads this mapping and adds the markup; the labels and
tooltips are configured alongside it under `extra.interface_badges.labels`.

### Badging a link in the page body

Every sidebar entry is badged automatically. A link in the text is not, because a
cross-reference made in passing should not collect a tag. Mark the ones that should
carry it — a list of guides to choose between, not a mention mid-sentence:

```markdown
- [Training](training.md){ .interface-tag } — how `regrex/train.py` assembles a run
```

The badge is read from the same `interface_badges.pages` mapping, so a link tagged
this way cannot drift from the sidebar. [The guides landing page](../guides/index.md)
uses it on the first link of each bullet.

### Cache-busting assets

`docs/stylesheets/extra.css` and the files in `docs/javascripts/` are referenced
from `mkdocs.yml` with a `?v=` query string. After editing one, refresh its value
or readers keep the cached copy against freshly built pages:

```bash
shasum -a 256 docs/stylesheets/extra.css | cut -c1-12
```

Paste the first 12 characters into that file's `?v=` in `mkdocs.yml`.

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
| `gen-files` | Runs `scripts/gen_api_pages.py` to build the API reference |
| `git-revision-date-localized` | "Last updated" timestamps |

## Tutorials

Tutorials in `tutorials/` are maintained only as Jupytext percent-format `.py`
scripts. Generated `.ipynb` files and their outputs are build artifacts and
must not be committed.

For editable local notebooks, run `uv sync --extra notebooks` followed by
`uv run regrex-tutorials --output-dir tutorials/notebooks`. This exports without
execution and protects existing notebooks from accidental overwrites. See
[installation](../getting-started/installation.md#exporting-tutorial-notebooks)
for GitHub package installs and output-directory options. Continue editing the
percent-format sources when contributing changes.

Update the [tutorial overview](../tutorials/index.md) when adding or changing a
workflow, and keep its data/compute requirements aligned with the source and manifest.
The Tutorials navigation entry opens this overview before any notebook.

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
| Python quick start: from DNA to a plot | GPU | Public pretrained Enformer predicts K562/HepG2 CAGE for checksum-verified HBE1 and ACTB sequences; checks track identities, output dimensions, and promoter activity patterns | Keep both static Quick Start figures in sync with the executed notebook; HBE1 overlaps Enformer's training split and ACTB overlaps its validation split, so the loci demonstrate the API rather than independent performance. |
| Building a peak-regression dataset store | Manual | Human M1 10X Multiome FASTA, peaks and per-cell-type bigWigs; data preparation for the DilatedCNN workflow | Requires the tutorial's S3 files; document download size, access requirements, and runtime before presenting it as a quick public example. |
| Training a Dilated CNN for peak regression | Manual | Trains on the real human M1 dataset with explicit splits and W&B logging | Requires the preceding store, a BF16-capable CUDA GPU, and a writable W&B project; full 100-epoch run, not a quick CPU demo. |
| Dilated CNN finetuning | CPU | Self-contained finetuning API scaffold | Either replace synthetic targets with a small public biological dataset and public checkpoint, or retain the explicit scaffold label; add an evaluation figure and expected result. |
| Training Enformer from scratch | Manual | Optional TFRecord preparation, Data/Model/Training workflow, checkpoint reload and measured/pretrained profile comparison | Requires a prepared barnyard store and a CUDA GPU with BF16 support; downloads public Enformer weights for the final figure. Four training batches teach the API; the separately pretrained model illustrates a completed run. CLI configs use illustrative one-epoch budgets and document multi-GPU settings. |
| AlphaGenome lentiMPRA finetuning | GPU | Executes checksum-verified preparation of the human_legnet table pinned to one commit, store preparation, pretrained-encoder fine-tuning through `Training.run` with verified encoder updates, best-checkpoint reload, held-out evaluation, and plotting in a bounded preview mode | Full mode trains the complete split for four epochs and scores the whole test fold; review its values and tolerance before citing them. |
| Implement a new model | CPU | Self-contained `BaseModel` contract and gradient checks | Add a short expected-output summary; otherwise portable. |
| Inference fill strategies | GPU | Reproducible synthetic comparison with a pretrained model | Record model-download/cache requirements, expected runtime and memory, and the interpretation of the plotted differences. |
| Genomic region visualization | GPU | Exercises the complete plotting API with synthetic tracks | Keep the synthetic-data warning prominent; add a small public real-locus example when versioned public annotations are available. |
| Enformer attribution at a promoter, by cell type | GPU | Explains K562 CAGE at the HBE1 promoter with one integrated-gradients call, checks the completeness residual and annotates JASPAR 2024 motif hits; an optional ALB example and descriptive motif comparison follow. Reads checksum-pinned inputs from `s3://regrex-data/tutorial/attribution/v2/` | Needs a ~14 GB GPU and about 4 minutes; rebuild the inputs with `scripts/prepare_attribution_tutorial_data.py` and publish changed contents as a new version; the loci are chosen as clear examples, so keep motif overlap described as overlap, not factor identification, and keep the link to the LDLR page. |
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
notebooks whose source hash is stale.

### Maintaining the Python quick start

The Quick Start page includes named code sections directly from
`tutorials/api_quick_start.py` through MkDocs snippets. Edit that source to keep the
page and executable notebook aligned. Run it with the tutorial runner's
`--execution gpu --name api_quick_start` selection. The static
`docs/assets/quick-start-hbe1.png` and `docs/assets/quick-start-actb.png` are the
notebook's PNG figure outputs, exported without redrawing or recoloring them; regenerate
them when the example changes. Their captions must retain the prediction/measurement
distinction and the Enformer split overlap caveat.

### Reviewing a PR preview

Every pull request from a branch in this repository gets its own documentation site:

`https://reimagined-lamp-kznyv6q.pages.github.io/previews/pr-N/`

| What you want | What to do | What the preview shows |
|---------------|------------|------------------------|
| Check pages, navigation, and tutorial text | Push to the PR | Source-only site: every page, tutorials without outputs |
| Check that tutorials run and their outputs | Add the `docs-preview` label | Executed site: outputs for every `cpu` and `gpu` tutorial |

A bot comment on the PR links the preview and names the commit it was built from.
Each later push updates the same comment and the same URL. Closing or merging the PR
removes the preview. The site uses the repository's Pages access policy, so a
private site requires GitHub sign-in.

**Source-only preview.** After **Validate Tutorials** builds the documentation with
`mkdocs build --strict`, it publishes the build to the preview URL. Tutorials are
converted but not executed.

**Executed preview.** With the `docs-preview` label, every push also runs **Run
Tutorials on Beaker**. The executed site replaces the source-only one at the same
URL, usually after the source-only preview appears. A source-only build never
replaces an executed build of the same commit. Tutorials classified as `blocked`
or `manual` keep an explicit non-executed notice. Remove the label when the
tutorials no longer need re-running, because each push uses a Beaker GPU.

To execute without the label, dispatch **Run Tutorials on Beaker** with the PR
number and its current full 40-character head SHA. Keep `dry_run` enabled to
validate the Beaker specification without submitting it.

### Automated executed previews

`.github/workflows/tutorials-beaker.yaml` is the single canonical execution
path for runnable tutorials.

```mermaid
flowchart TB
    A["Push to a PR"]
    B["Validate Tutorials<br/>validate + strict source-only build"]
    C["Source-only preview<br/>/previews/pr-N/"]
    D{"docs-preview label?"}
    E["Archive exact head SHA<br/>temporary Beaker dataset"]
    F["Credential-free Beaker task<br/>execute CPU then GPU tutorials"]
    G["Strict MkDocs build<br/>site + notebooks + recorded SHA"]
    H["Verify recorded SHA<br/>still equals PR head"]
    K["Executed preview<br/>same URL"]
    L["PR closed or merged"]
    M["Delete preview"]

    A --> B --> C
    A --> D -->|yes| E --> F --> G --> H --> K
    C --> L
    K --> L --> M
```

The GitHub runner checks out the PR head SHA and creates a credential-free
`git archive`. It uploads that archive as a temporary Beaker dataset mounted
read-only at `/source`. The Beaker task has no GitHub or Beaker credentials. It
executes the `cpu` and `gpu` tutorial classes into one notebook directory, builds
the site, and records the source SHA in `commit-sha.txt`. The submission tooling
itself comes from `dev`.

The submission script downloads the result and deletes the temporary source
dataset. The publication job keeps the result as a 14-day artifact, checks the
recorded SHA against the current PR head, and copies only the completed static
site to `gh-pages`. It waits for GitHub Pages before updating the PR comment.

Each PR runs at most one Beaker execution at a time. A push during a run queues
the new head; a further push replaces that queued run. The running execution is
never cancelled, but it skips publishing if the PR has moved on or closed. Every preview
and production writer pushes to `gh-pages` through `scripts/pages_branch.sh`,
which retries against the latest remote branch. Previews therefore never wait
behind, or cancel, a production deploy.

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

1. Store the read-only Beaker token as the repository secret `BEAKER_TOKEN_TEMP`.
2. Create the `docs-preview` label.

Previews run only for branches in this repository, whose authors can already use
repository secrets in pull-request workflows. Adding the label is the opt-in for
Beaker compute; no deployment approval is required.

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
