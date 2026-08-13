"""Callback that logs per-assay correlation scatter plots to W&B."""

import matplotlib

matplotlib.use("Agg")  # headless backend — must be set before importing pyplot
import lightning as L
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from regrex.training.metrics import parse_assay_groups
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


class CorrelationScatterCallback(L.Callback):
    """Log per-assay-group train vs val correlation scatter plots to W&B.

    For each (species, assay) pair, plots training correlation (x-axis) vs
    validation correlation (y-axis) across all output tracks in that group.
    Each point is one track. Falls back to a val-only histogram when epoch-level
    training correlations are not yet available (e.g. first epoch).

    Reads ``_latest_val_corrs`` and ``_latest_train_epoch_corrs`` stored by
    :class:`~regrex.models.lightning_module.BaseLightningModule` after each epoch.

    Designed for large multi-track models (Enformer, Borzoi) where per-track W&B
    scalars are suppressed by ``per_track_logging_threshold``.

    Args:
        log_every_n_epochs: Interval between plot logs (default 5 to reduce W&B storage).
        min_group_size: Skip assay groups with fewer than this many tracks.
        group_n_tokens: Fallback number of ``_``-delimited tokens from the track
            description to use as the group label.  Ignored when *group_re* is set,
            and unused when the module supplies grouping.
        metric_key: Which per-target metric to plot.  Must match the ``log_key``
            attribute of the metric class (e.g. ``"corr"``, ``"ccc"``).
        group_re: Fallback regex with one capture group applied to track names to
            extract the group label (see :func:`~regrex.training.metrics.parse_assay_groups`).

    Note:
        Grouping is taken from ``pl_module.assay_groups`` when available, so plots and the
        per-assay scalar keys always use the same groups; *group_n_tokens* / *group_re* only
        apply to modules that do not provide it.
    """

    def __init__(
        self,
        log_every_n_epochs: int = 5,
        min_group_size: int = 2,
        group_n_tokens: int = 1,
        metric_key: str = "corr",
        group_re: str | None = None,
    ) -> None:
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs
        self.min_group_size = min_group_size
        self.group_n_tokens = group_n_tokens
        self.metric_key = metric_key
        self.group_re = group_re

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Create and log correlation scatter plots per assay group."""
        if trainer.current_epoch % self.log_every_n_epochs != 0:
            return
        if not trainer.logger:
            return

        val_per_target: dict = getattr(pl_module, "_latest_val_per_target", {})
        train_per_target: dict = getattr(pl_module, "_latest_train_per_target", {})
        mode: str = getattr(pl_module, "mode", "single-species")
        species_list: list[str] = list(getattr(pl_module, "species", []))

        if not val_per_target or not species_list:
            return

        figures: dict[str, plt.Figure] = {}
        for sp in species_list:
            val_c = val_per_target.get(sp, {}).get(self.metric_key)
            if val_c is None:
                continue

            if mode in ("multi-species", "cross-species"):
                _fn = getattr(pl_module, "_target_names_for_species", None)
                names: list[str] = _fn(sp) if callable(_fn) else []
            else:
                target_names = getattr(getattr(pl_module, "model", None), "target_names", [])
                names = target_names if isinstance(target_names, list) else list(target_names)

            if not names:
                continue

            val_arr = val_c.numpy() if hasattr(val_c, "numpy") else np.asarray(val_c)
            train_c = train_per_target.get(sp, {}).get(self.metric_key)
            train_arr = (
                (train_c.numpy() if hasattr(train_c, "numpy") else np.asarray(train_c)) if train_c is not None else None
            )

            _assay_groups = getattr(pl_module, "assay_groups", None)
            _has_grouping = bool(getattr(pl_module, "has_assay_grouping", False))
            if callable(_assay_groups) and (_has_grouping or self.group_re is not None):
                groups = _assay_groups(names, sp if mode != "single-species" else "")
            elif self.group_re is not None:
                groups = parse_assay_groups(names, self.group_n_tokens, self.group_re)
            else:
                # No explicit assay grouping configured — plot a single "all" histogram
                # covering every track rather than inventing groups from opaque names.
                groups = {"all": list(range(len(names)))}
            for assay, indices in groups.items():
                if len(indices) < self.min_group_size:
                    continue

                idx = np.asarray(indices)
                fig = self._make_figure(
                    val_arr[idx],
                    train_arr[idx] if train_arr is not None else None,
                    assay,
                    sp,
                    trainer.current_epoch,
                    self.metric_key,
                )
                key = (
                    f"val__{self.metric_key}_scatter__{sp}__{assay}"
                    if mode != "single-species"
                    else f"val__{self.metric_key}_scatter__{assay}"
                )
                figures[key] = fig

        if figures:
            self._log_to_wandb(trainer, figures)
            for fig in figures.values():
                plt.close(fig)

    def _make_figure(
        self,
        val_corrs: np.ndarray,
        train_corrs: np.ndarray | None,
        assay: str,
        species: str,
        epoch: int,
        metric_key: str = "corr",
    ) -> plt.Figure:
        """Build a histogram of per-track metric values for one assay group.

        Args:
            val_corrs: ``(n_tracks,)`` validation metric values.
            train_corrs: ``(n_tracks,)`` training metric values, or None.
            assay: Assay label used in the title.
            species: Species label used in the title.
            epoch: Current epoch for the title.
            metric_key: Metric name used for axis labels.

        Returns:
            Matplotlib figure (caller must close it).
        """
        # Figure() bypasses pyplot's global registry, so many figures per epoch
        # don't trip matplotlib's `figure.max_open_warning`.
        fig = Figure(figsize=(5, 3))
        ax = fig.subplots()
        n = len(val_corrs)
        all_vals = np.concatenate([val_corrs, train_corrs]) if train_corrs is not None else val_corrs
        lo = float(np.nanmin(all_vals)) - 0.05
        hi = float(np.nanmax(all_vals)) + 0.05
        bins: list[float] = list(np.linspace(max(lo, -1.05), min(hi, 1.05), min(n + 1, 20)))
        if train_corrs is not None:
            ax.hist(train_corrs, bins=bins, alpha=0.5, label="Train", color="steelblue", edgecolor="none")
        ax.hist(val_corrs, bins=bins, alpha=0.7, label="Val", color="coral", edgecolor="none")
        if train_corrs is not None:
            ax.legend(fontsize=8)
        ax.axvline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.4)
        ax.set_xlabel(metric_key)
        ax.set_ylabel("Tracks")
        ax.set_title(f"{assay} (n={n}, epoch {epoch})")
        fig.tight_layout()
        return fig

    @staticmethod
    def _log_to_wandb(trainer: L.Trainer, figures: dict[str, plt.Figure]) -> None:
        """Log figures as W&B images.

        Args:
            trainer: Lightning trainer with an attached logger.
            figures: Mapping from W&B metric key to matplotlib figure.
        """
        try:
            import wandb
        except ImportError:
            logger.warning("wandb not available; skipping correlation scatter plots")
            return

        log_dict: dict = {key: wandb.Image(fig) for key, fig in figures.items()}
        log_dict["epoch"] = trainer.current_epoch
        experiment = getattr(getattr(trainer, "logger", None), "experiment", None)
        if experiment is not None and hasattr(experiment, "log"):
            experiment.log(log_dict)
        else:
            logger.warning("Logger does not support experiment.log; skipping correlation scatter plots")
