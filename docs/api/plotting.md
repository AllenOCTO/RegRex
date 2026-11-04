# Plotting API

`regrex.plotting` holds the publication style and the plotting primitives shared by
tutorials, evaluation, interpretation, generation and training callbacks. Every helper
draws on caller-supplied axes or a new styled figure, returns the figure (or
`(figure, axes)` for multi-row layouts), never writes files and never changes global
Matplotlib state.

A first plot needs nothing but arrays. Helpers that create their own figure apply the
publication style while they draw and return the figure for export:

```python
import numpy as np
from regrex.plotting import export_figure, plot_tracks

rng = np.random.default_rng(0)
x = np.arange(0, 4096, 128) + 64  # bin centres in bp
profiles = rng.gamma(2.0, 1.0, size=(x.size, 2))  # (L, C): two tracks over 32 bins
fig, axes = plot_tracks(profiles, ["Microglia", "Astrocytes"], x=x, highlight=[(1024, 1536)], highlight_labels=["enhancer"])
export_figure(fig, "tracks", formats=("png",), dpi=150)
```

## Style contract

- **Opt in once.** Helpers style the figures they create and leave global settings alone. For
  figures you compose yourself, wrap the block in `with publication_style():`, which restores
  the previous settings on exit and is the form to use in reusable code. In a notebook you may
  instead call `plt.style.use(PUBLICATION_RC)` once at the top; that deliberately changes the
  process-wide Matplotlib settings for everything drawn afterwards.
- **Sizes.** `COLUMN_WIDTH` (3.5 in) and `DOUBLE_COLUMN_WIDTH` (7.2 in) match common journal
  limits; fonts are 7–9 pt so a figure saved at these widths reads at print size.
- **Colours by job.** `NUCLEOTIDE_COLORS` identify displayed bases (C is always blue),
  `CATEGORY_COLORS` identify series in a fixed Okabe–Ito order and are never cycled
  (`category_colors` raises beyond eight; `ordered_colors` falls back to a monotone ramp),
  `SIGNAL_COLORS` carry recurring meanings (observed, predicted, reference, alternative,
  positive, negative, highlight), `SEQUENTIAL_CMAP` encodes magnitudes and `DIVERGING_CMAP`
  signed values centred on zero. Externally defined palettes such as the ENCODE cCRE colours
  stay with their owner module.
- **Legends under the panel.** `legend_below(ax)` places a frameless horizontal key centred
  under the x label, as ggplot does, so nothing sits on the data. Entries wrap after four
  columns, earlier when fewer fit the figure width, and labels still too long for one column
  break over several lines, so the key always lies inside the saved canvas with every label
  intact. Stacked figures (tracks, per-track logos, genomic browsers) carry one key under the
  bottom row.
- **Budgets.** Helpers emit a `PlotBudgetWarning` (and a log warning) when asked to draw more
  points than is readable or fast: 50 000 scatter points, 2 000 logo positions, 200 000 track
  points or 250 000 heatmap cells. Aggregate or crop, or raise the `max_*` argument on purpose.
- **Export.** `export_figure(fig, "figure", formats=("pdf", "svg", "png"), dpi=300, width=3.5)`
  writes vector and raster files at exactly the requested dimensions, whatever `savefig.bbox`
  the active style sets: a 3.5 in request gives a 3.5 in PDF page and a `3.5 * dpi` pixel PNG,
  with subplot layouts re-fitted to the canvas rather than cropped. Content that would still
  fall outside the canvas is reported with a warning. Fonts are embedded as TrueType so text
  stays editable.
- **Accessibility.** `simulate_color_vision_deficiency` and `contrast_ratio` let you check a
  palette; `scripts/plotting_gallery.py` renders every family with protan, deutan and tritan
  swatches for review.

Composing several helpers on your own axes: `scores` are `(L, 4)` contribution scores with
their `(L,)` integer `sequence` starting at input position `start`, `tss` is the input
position of the transcription start site, and `measured` / `predicted` are paired effects with
a boolean `significant` mask. Caller-owned figures are not laid out by the helpers, so call
`fig.tight_layout()` before exporting; otherwise the legend under the right panel falls below
the canvas (and `export_figure` warns).

```python
import matplotlib.pyplot as plt
from regrex.plotting import export_figure, plot_contribution_scores, plot_measured_predicted, publication_style

with publication_style():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [2, 1]})
    plot_contribution_scores(scores, sequence, ax=axes[0], start=start, origin=tss, strand="-", mark=tss, tick_step=25)
    plot_measured_predicted(measured, predicted, ax=axes[1], highlight=significant, highlight_label="P < 1e-5")
    fig.tight_layout()
    export_figure(fig, "figure_2", formats=("pdf", "png"))
```

## Gallery

Rendered by `uv run python scripts/plotting_gallery.py --output-dir docs/assets/plotting --formats png --dpi 130`
on asymmetric synthetic data, so every family can be checked at a glance.

| Family | Figure |
|---|---|
| Palette swatches with protan, deutan and tritan simulation | ![Palette swatches](../assets/plotting/palette_swatches.png) |
| Contribution logos: forward, reverse strand and per-base bars with motif boxes and TSS | ![Contribution logos](../assets/plotting/contribution_logos.png) |
| Stacked genomic tracks over a target underlay with a highlighted interval | ![Tracks](../assets/plotting/tracks.png) |
| Measured versus predicted with highlighted subset and metrics on the drawn points | ![Scatter](../assets/plotting/scatter.png) |
| Diverging heatmap with a missing cell | ![Heatmap](../assets/plotting/heatmap_diverging.png) |
| Unequal column groups with hidden individual labels | ![Grouped heatmap](../assets/plotting/heatmap_grouped.png) |
| Box and violin views of identical prepared groups, with deterministic points and empty/constant groups | ![Distributions](../assets/plotting/distributions.png) |
| Grouped and signed bars | ![Grouped bars](../assets/plotting/grouped_bars.png) ![Signed bars](../assets/plotting/signed_bars_categories.png) |
| ROC curves | ![ROC](../assets/plotting/roc.png) |
| Two-panel manuscript export at double-column width | ![Manuscript panel](../assets/plotting/manuscript_two_panel.png) |
| Contribution rows per cell type | ![One contribution logo row per cell type on a shared scale](../assets/plotting/contribution_tracks.png) |

## Sequence logos and per-base bars

::: regrex.plotting.logos
    options:
      show_source: true

## Genomic tracks

Tracks are drawn as full bins around their centres, so the first and last bins keep their
outer halves and a single bin is visible. Without `bin_width`, neighbouring bins meet halfway
between their centres. With `bin_width`, every bin is exactly that wide: centres further apart
leave a gap with no signal, and centres closer together are rejected because the bins would
overlap. Both y limits come from the predictions and the reference underlay together, shared
across rows by default (`share_y=True`) or per row. Limits you fix with `set_xlim`/`set_ylim`,
before a call or between calls, are kept: the helper leaves matplotlib's autoscaling on, so the
x range covers every bin drawn on the axes and on axes sharing its x axis, and the y range grows
over earlier content. A prediction over part of a locus therefore never trims the full-length
target beside it.

::: regrex.plotting.tracks
    options:
      show_source: true

## Measured versus predicted

::: regrex.plotting.scatter
    options:
      show_source: true

## Bars, heatmaps and curves

::: regrex.plotting.bars
    options:
      show_source: true

### Grouped heatmaps

`column_groups` annotates the matrix exactly as supplied; it never sorts columns or
normalizes scores. Each tuple is `(label, start, end)`, a half-open column-index span.
For example, `[0, 3)` covers columns 0, 1 and 2: the label is at 1 and its right
separator is at 2.5, between cells. Spans must be nonempty, ordered, non-overlapping
integer intervals within the matrix; gaps are allowed. Interior edges are drawn once.
Group labels remain visible when individual column labels are omitted or hidden by
`max_tick_labels`.

```python
from regrex.plotting import plot_heatmap

fig = plot_heatmap(
    np.arange(24).reshape(3, 8),
    column_groups=[("Glia", 0, 3), ("Neurons", 3, 8)],
    group_xlabel="Annotated target group",
    group_label_rotation=0,
    colorbar_label="Prepared activity",
)
```

| Option | Meaning |
|---|---|
| `column_groups=None` | No top axis or separators; existing ungrouped behaviour is unchanged |
| `group_xlabel=""` | Optional label above the group axis |
| `group_label_rotation=90` | Group-label rotation in degrees |

The evaluation wrapper owns `PredictionMatrix`, `GroupSpan`, normalization, ordering,
CSV data and file naming. It converts spans to plain tuples for this helper and keeps
its existing write/close/return-path contract; the plotting package imports no
evaluation types. On supplied axes the caller owns final layout, as with other helpers.

::: regrex.plotting.heatmaps
    options:
      show_source: true

::: regrex.plotting.curves
    options:
      show_source: true

## Grouped distributions

Pass already-prepared one-dimensional arrays and ordered display labels. The helper
draws descriptive box/violin summaries, but never loads datasets, samples, filters,
normalizes, computes evaluation scores or writes files. Callers retain statistics,
sample-count labels and domain-specific decorations such as the confidence-gap zero line.

```python
from regrex.plotting import plot_distributions

groups = [np.array([0.2, 0.8, 0.4]), np.array([0.5]), np.array([])]
fig = plot_distributions(
    groups, ["Glia (n=3)", "Neuron (n=1)", "Empty (n=0)"],
    kind="violin", points=True, seed=7, ylabel="Prepared activity",
)
```

| Input or option | Behaviour |
|---|---|
| Empty array | Labelled blank slot; no observations invented |
| No groups, mismatched labels, non-1-D arrays | `ValueError` |
| NaN or infinity | `ValueError`; the caller must explicitly choose a filtering policy |
| Singleton or constant array | Horizontal mark for violin (no KDE); degenerate Matplotlib box for box view |
| `colors` | One colour per group; defaults to the shared ordered palette |
| `showmedians`, `showmeans`, `showextrema`, `showfliers` | Control descriptive summaries; fliers apply to boxes only |
| `points=True`, `jitter=0.15`, `seed=0` | All supplied observations, with reproducible local jitter; no global random-state changes |
| `point_color`, `point_size`, `point_alpha` | Overlay appearance; independent of summary visibility |
| `label_rotation`, `ax`, `figsize` | Tick orientation and the usual axes/figure ownership contract |

Counts and group order are never inferred from a table. Empty slots keep their position,
and both views and point overlays use the exact supplied arrays. Large overlays warn
via `max_points` without downsampling. Singleton/constant violin marks remain visible
even with all summary options disabled.

::: regrex.plotting.distributions
    options:
      show_source: true

## Annotations

::: regrex.plotting.annotations
    options:
      show_source: true

## Style and palettes

::: regrex.plotting.style
    options:
      show_source: true

::: regrex.plotting.palettes
    options:
      show_source: true
