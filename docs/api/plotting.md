# Plotting API

`regrex.plotting` holds the publication style and the plotting primitives shared by
tutorials, evaluation, interpretation, generation and training callbacks. Every helper
draws on caller-supplied axes or a new styled figure, returns the figure (or
`(figure, axes)` for multi-row layouts), never writes files and never changes global
Matplotlib state.

## Style contract

- **Opt in once.** Helpers style the figures they create. For figures you compose yourself,
  call `plt.style.use(PUBLICATION_RC)` at the top of a notebook or wrap a block in
  `with publication_style():`. Neither leaks into other code paths.
- **Sizes.** `COLUMN_WIDTH` (3.5 in) and `DOUBLE_COLUMN_WIDTH` (7.2 in) match common journal
  limits; fonts are 7–9 pt so a figure saved at these widths reads at print size.
- **Colours by job.** `NUCLEOTIDE_COLORS` identify displayed bases (C is always blue),
  `CATEGORY_COLORS` identify series in a fixed Okabe–Ito order and are never cycled
  (`category_colors` raises beyond eight; `ordered_colors` falls back to a monotone ramp),
  `SIGNAL_COLORS` carry recurring meanings (observed, predicted, reference, alternative,
  positive, negative, highlight), `SEQUENTIAL_CMAP` encodes magnitudes and `DIVERGING_CMAP`
  signed values centred on zero. Externally defined palettes such as the ENCODE cCRE colours
  stay with their owner module.
- **Budgets.** Helpers emit a `PlotBudgetWarning` (and a log warning) when asked to draw more
  points than is readable or fast: 50 000 scatter points, 2 000 logo positions, 200 000 track
  points or 250 000 heatmap cells. Aggregate or crop, or raise the `max_*` argument on purpose.
- **Export.** `export_figure(fig, "figure", formats=("pdf", "svg", "png"), dpi=300, width=3.5)`
  writes vector and raster files at explicit manuscript dimensions; fonts are embedded as
  TrueType so text stays editable.
- **Accessibility.** `simulate_color_vision_deficiency` and `contrast_ratio` let you check a
  palette; `scripts/plotting_gallery.py` renders every family with protan, deutan and tritan
  swatches for review.

```python
import matplotlib.pyplot as plt
from regrex.plotting import PUBLICATION_RC, export_figure, plot_contribution_scores, plot_measured_predicted

plt.style.use(PUBLICATION_RC)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [2, 1]})
plot_contribution_scores(scores, sequence, ax=axes[0], start=start, origin=tss, strand="-", mark=tss, tick_step=25)
plot_measured_predicted(measured, predicted, ax=axes[1], highlight=significant, highlight_label="P < 1e-5")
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
| Grouped and signed bars | ![Grouped bars](../assets/plotting/grouped_bars.png) ![Signed bars](../assets/plotting/signed_bars_categories.png) |
| ROC curves | ![ROC](../assets/plotting/roc.png) |
| Two-panel manuscript export at double-column width | ![Manuscript panel](../assets/plotting/manuscript_two_panel.png) |
| Illustrated explainer | ![Illustrated explainer](../assets/plotting/illustrated_explainer.png) |

## Illustrated figures

Documentation introductions and workflow explainers may use the comic RegRex look instead of
the publication style: cream paper, thick near-black inked lines with a slight hand-drawn wobble
and the logo-derived `BRAND_COLORS` (Rex green for the main thread, purple for models and
analysis). Wrap the figure in `with illustrated_style():`; every helper works unchanged, and the
numbers it draws still come from the data. Keep results figures in the publication style and let
an illustrated panel introduce the question beside them. Characters and props (Professor Rex,
the DNA guitar) are artwork rather than Matplotlib output; add them in the page layout.

## Sequence logos and per-base bars

::: regrex.plotting.logos
    options:
      show_source: true

## Genomic tracks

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

::: regrex.plotting.heatmaps
    options:
      show_source: true

::: regrex.plotting.curves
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
