"""Publication-style plotting shared by tutorials, evaluation, interpretation and training.

Every helper draws on caller-supplied axes or a new styled figure, returns the figure (or
``(figure, axes)`` for multi-row layouts), never writes files and never changes global Matplotlib
state. Opt in to the style for your own figures with ``plt.style.use(PUBLICATION_RC)``.
"""

from regrex.plotting.annotations import mark_position, relative_ticks, shade_regions
from regrex.plotting.bars import plot_grouped_bars, plot_signed_bars
from regrex.plotting.curves import plot_roc
from regrex.plotting.heatmaps import plot_heatmap
from regrex.plotting.illustrated import REX_POSES, add_margin_note, add_rex, pixel_font, rex_image
from regrex.plotting.logos import plot_contribution_scores, plot_contribution_tracks
from regrex.plotting.palettes import (
    CATEGORY_COLORS,
    DIVERGING_CMAP,
    NUCLEOTIDE_COLORS,
    REGREX_COLORS,
    SEQUENTIAL_CMAP,
    SIGNAL_COLORS,
    category_colors,
    colors_for_labels,
    contrast_ratio,
    nucleotide_color_scheme,
    ordered_colors,
    simulate_color_vision_deficiency,
)
from regrex.plotting.scatter import paired_metrics, plot_measured_predicted
from regrex.plotting.style import (
    COLUMN_WIDTH,
    DOUBLE_COLUMN_WIDTH,
    ILLUSTRATED_RC,
    PUBLICATION_RC,
    PlotBudgetWarning,
    export_figure,
    font_scale_rc,
    illustrated_style,
    legend_below,
    publication_style,
    style_axis,
)
from regrex.plotting.tracks import create_track_plot, plot_tracks

__all__ = [
    "plot_contribution_tracks",
    "legend_below",
    "colors_for_labels",
    "add_rex",
    "add_margin_note",
    "pixel_font",
    "rex_image",
    "REX_POSES",
    "REGREX_COLORS",
    "CATEGORY_COLORS",
    "COLUMN_WIDTH",
    "DIVERGING_CMAP",
    "DOUBLE_COLUMN_WIDTH",
    "ILLUSTRATED_RC",
    "NUCLEOTIDE_COLORS",
    "PUBLICATION_RC",
    "SEQUENTIAL_CMAP",
    "SIGNAL_COLORS",
    "PlotBudgetWarning",
    "category_colors",
    "contrast_ratio",
    "create_track_plot",
    "export_figure",
    "font_scale_rc",
    "illustrated_style",
    "mark_position",
    "nucleotide_color_scheme",
    "ordered_colors",
    "paired_metrics",
    "plot_contribution_scores",
    "plot_grouped_bars",
    "plot_heatmap",
    "plot_measured_predicted",
    "plot_roc",
    "plot_signed_bars",
    "plot_tracks",
    "publication_style",
    "relative_ticks",
    "shade_regions",
    "simulate_color_vision_deficiency",
    "style_axis",
]
