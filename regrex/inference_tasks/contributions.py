"""Contribution scores task."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from regrex.data.inputs.base import BaseSequenceData
from regrex.models.base import BaseModel
from regrex.utils.crop_geometry import center_pad_offsets
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def run_contributions(
    model: BaseModel,
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    output_dir: Path,
) -> None:
    """Compute and plot contribution scores for the first N sequences.

    Supports both gradient-based methods (model-agnostic) and tangermeme-based
    methods (optimized for Enformer). The backend is selected via
    `method.backend` config.

    Args:
        model: Model implementing BaseModel.
        seq_data: BaseSequenceData carrying encoded sequences and optional metadata.
        cfg: Full config with contribution parameters in `method`.
        output_dir: Directory for saved outputs.
    """
    from regrex.plotting import plot_contribution_scores
    from regrex.utils.sequence_encoding import indices_to_onehot

    cont_cfg = cfg.method
    backend = cont_cfg.get("backend", "gradient")
    n = min(cont_cfg.n_sequences, len(seq_data))
    species_col = cfg.data.get("species_column")
    default_species = cfg.get("species", "human")
    seq_col = cfg.data.sequence_column
    input_len = seq_data.input_length
    integer_encoded = seq_data.integer_encoded
    original_lengths = seq_data.original_lengths
    meta = seq_data.metadata_df

    row_species = (
        sorted(set(meta[species_col].iloc[:n])) if species_col and species_col in meta.columns else [default_species]
    )
    target_indices = _resolve_target_indices(cont_cfg, model, row_species)

    # Multi-target settings
    multi_cfg = cont_cfg.get("multi_target", {})
    save_individual = multi_cfg.get("save_individual", True) if len(target_indices) > 1 else False
    aggregate = multi_cfg.get("aggregate", False) if len(target_indices) > 1 else False
    output_subdir = multi_cfg.get("output_subdir", "by_target")

    by_target_dir = output_dir / output_subdir
    if save_individual:
        by_target_dir.mkdir(exist_ok=True)

    logger.info(f"Computing contributions using {backend} backend for {len(target_indices)} target(s)")
    device = str(seq_data.device)
    dpi = cfg.plot.dpi
    max_plot_points = cfg.plot.max_plot_points

    all_attributions: dict[str, Any] | None = {} if aggregate else None

    for target_idx in tqdm(target_indices, desc="Processing targets", disable=len(target_indices) == 1):
        target_str = str(target_idx) if target_idx is not None else "all"
        logger.info(f"\nProcessing target: {target_str}")

        if save_individual and len(target_indices) > 1:
            curr_output_dir = by_target_dir / f"target_{target_str}"
            curr_output_dir.mkdir(exist_ok=True)
        else:
            curr_output_dir = output_dir

        for i in tqdm(range(n), desc=f"Computing attributions (target {target_str})", leave=False):
            row = meta.iloc[i]
            species = row[species_col] if species_col and species_col in meta.columns else default_species
            seq_tensor = integer_encoded[i : i + 1].to(device)

            if backend == "tangermeme":
                attributions, scores_tensor = _compute_tangermeme(
                    model,
                    seq_tensor,
                    seq_data.content_mask[i : i + 1],
                    target_idx,
                    cont_cfg,
                    device,
                    species,
                    indices_to_onehot,
                    row=i,
                )
                if aggregate:
                    if target_idx not in all_attributions:
                        all_attributions[target_idx] = []
                    all_attributions[target_idx].append(attributions)
            else:
                scores_tensor, attributions = _compute_gradient(
                    model, seq_data, i, target_idx, cont_cfg, species, cfg.get("seed")
                )

            scores_np = scores_tensor[0, 0].detach().cpu().numpy()  # (L, 4)

            # Crop to the actual sequence region (non-padding)
            if seq_col in row and pd.notna(row[seq_col]):
                raw_len = original_lengths[i]
            else:
                raw_len = input_len

            raw_len = min(raw_len, input_len)
            left_pad, _ = center_pad_offsets(raw_len, input_len)
            scores_crop = scores_np[left_pad : left_pad + raw_len]
            seq_crop = integer_encoded[i].cpu().numpy()[left_pad : left_pad + raw_len]

            title = _build_title(i, target_indices, target_str, meta, cfg, seq_col, row)

            _save_contribution_plots(
                scores_crop,
                seq_crop,
                title,
                i,
                target_str,
                target_indices,
                cont_cfg,
                curr_output_dir,
                plot_contribution_scores,
                dpi=dpi,
            )

            if backend == "tangermeme":
                _save_tangermeme_plots(
                    attributions,
                    title,
                    i,
                    target_str,
                    target_indices,
                    curr_output_dir,
                    dpi=dpi,
                    max_plot_points=max_plot_points,
                )

        logger.info(f"Saved {n} contribution plots for target {target_str} to {curr_output_dir}")

    if aggregate and all_attributions:
        _save_aggregate_stats(all_attributions, target_indices, n, output_dir)


#: ``resolve_targets`` modes whose result depends on the species' tracks.
_SPECIES_DEPENDENT_MODES = frozenset({"pattern", "all"})


def _resolve_target_indices(cont_cfg: DictConfig, model: BaseModel, row_species: list) -> list:
    """Resolve target indices from config, by name for the species the rows are predicted with."""
    if cont_cfg.get("targets") is not None:
        from omegaconf import ListConfig

        from regrex.interpretation import resolve_targets
        from regrex.interpretation.gradient.attribution import select_tracks

        target_spec = cont_cfg.targets
        if isinstance(target_spec, (list, tuple, ListConfig)):
            target_indices = list(target_spec)
            logger.info(f"Using direct target list: {target_indices}")
        elif isinstance(target_spec, int):
            target_indices = [target_spec]
            logger.info(f"Using single target: {target_spec}")
        elif isinstance(target_spec, str):
            species = _single_species(model, row_species, target_spec)
            target_indices = select_tracks(model, target_spec, species=species)
            logger.info(f"Selected {len(target_indices)} targets matching {target_spec!r}")
        elif target_spec.get("mode") in _SPECIES_DEPENDENT_MODES:
            species = _single_species(model, row_species, target_spec)
            target_indices = (
                resolve_targets(target_spec, model=model)
                if species is None
                else resolve_targets(target_spec, model=model, species=species)
            )
            logger.info(f"Resolved {len(target_indices)} targets for contribution analysis")
        else:
            # Index modes (single, list, range) name the same positions in every species' head.
            target_indices = resolve_targets(target_spec, model=model)
            logger.info(f"Resolved {len(target_indices)} targets for contribution analysis")
    elif cont_cfg.get("target_idx") is not None:
        target_indices = [cont_cfg.target_idx]
    else:
        target_indices = [None]
    return target_indices


def _single_species(model: BaseModel, row_species: list, target_spec: object) -> str | None:
    """Return the one species whose track names *target_spec* is resolved against."""
    if len(row_species) > 1 and isinstance(model.target_names, dict):
        msg = (
            f"method.targets={target_spec!r} selects tracks by name, but the rows are predicted with "
            f"species {row_species}, whose tracks differ; run one species at a time or give track indices."
        )
        logger.error(msg)
        raise ValueError(msg)
    return row_species[0]


def _compute_tangermeme(
    model, seq_tensor, content_mask, target_idx, cont_cfg, device, species, indices_to_onehot, *, row: int
):
    """Compute attributions via tangermeme deep_lift_shap.

    ``content_mask`` ``(1, L)`` travels with the sequence so mask-aware models treat fill as
    fill and fill positions are held fixed and score zero. Sequence ``row`` shuffles its
    references with ``random_state + row``, as it would in one Python call over all sequences.
    """
    from regrex.interpretation import deep_lift_shap

    onehot = indices_to_onehot(seq_tensor).to(device)  # (1, length, 4)
    onehot = onehot.permute(0, 2, 1)  # (1, 4, length)
    random_state = cont_cfg.get("random_state", 42)

    attributions = deep_lift_shap(
        model=model,
        X=onehot,
        target=target_idx,
        n_shuffles=cont_cfg.get("n_shuffles", 10),
        batch_size=cont_cfg.get("batch_size", 1),
        random_state=None if random_state is None else random_state + row,
        device=device,
        species=species,
        completeness=cont_cfg.get("completeness", "report"),
        content_mask=content_mask,
    )
    scores_tensor = attributions.permute(0, 2, 1).unsqueeze(1)  # (1, 1, length, 4)
    return attributions, scores_tensor


def _compute_gradient(model, seq_data, idx, target_idx, cont_cfg, species, seed):
    """Compute attributions via gradient-based method.

    Options match `regrex.contributions()`. Sequence *idx* uses baseline seed
    `seed + idx`, as it would in one Python call over all sequences.
    """
    from omegaconf import ListConfig

    from regrex.interpretation import contribution_scores
    from regrex.interpretation.gradient.attribution import ATTRIBUTION_METHODS

    kwargs = {"batch_size": cont_cfg.get("batch_size", 1), "reduce_bins": cont_cfg.get("reduce_bins", "sum")}
    # Pass only the configured options that the selected algorithm takes.
    for name in ("bins", *sorted(ATTRIBUTION_METHODS.get(cont_cfg.algorithm, ()))):
        value = seed + idx if name == "seed" and seed is not None else cont_cfg.get(name)
        if value is not None:
            kwargs[name] = tuple(value) if isinstance(value, ListConfig) else value

    scores_tensor, _onehot = contribution_scores(
        model,
        seq_data[idx : idx + 1],
        target_idx=target_idx,
        method=cont_cfg.algorithm,
        species=species,
        **kwargs,
    )
    return scores_tensor, None


def _build_title(i, target_indices, target_str, meta, cfg, seq_col, row) -> str:
    """Build a descriptive title from metadata."""
    title_parts = [f"seq_{i}"]
    if len(target_indices) > 1:
        title_parts.append(f"target_{target_str}")
    for col in cfg.data.get("metadata_columns", []) or []:
        if col in meta.columns and col != seq_col and col in row and pd.notna(row[col]):
            title_parts.append(f"{col}={row[col]}")
    return "  |  ".join(title_parts)


def _save_contribution_plots(
    scores_crop,
    seq_crop,
    title,
    i,
    target_str,
    target_indices,
    cont_cfg,
    output_dir,
    plot_fn,
    *,
    dpi: int = 300,
) -> None:
    """Save contribution logo/bar plots."""
    max_logo_length = cont_cfg.get("max_logo_length", 5000)
    if len(scores_crop) <= max_logo_length:
        fig = plot_fn(scores_crop, seq_crop, style=cont_cfg.style, title=title)
        if len(target_indices) == 1:
            filename = f"contributions_{i}.png"
        else:
            filename = f"contributions_seq{i}_target{target_str}.png"
        fig.savefig(output_dir / filename, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        logger.info(
            f"Skipping detailed logo plot for sequence {i} (length {len(scores_crop)} > {max_logo_length}). "
            f"See importance track and zoomed logo plots instead."
        )


def _save_tangermeme_plots(
    attributions,
    title,
    i,
    target_str,
    target_indices,
    output_dir,
    *,
    dpi: int = 300,
    max_plot_points: int = 50000,
) -> None:
    """Create importance track and zoomed logo visualizations."""
    from regrex.plotting import SIGNAL_COLORS, plot_contribution_scores, publication_style

    importance = attributions.abs().sum(dim=1).squeeze(0)  # (length,)

    # Importance track
    seq_len = len(importance)

    if seq_len > max_plot_points:
        window_size = seq_len // max_plot_points
        importance_np = importance.cpu().numpy()
        trim_len = (len(importance_np) // window_size) * window_size
        importance_downsampled = importance_np[:trim_len].reshape(-1, window_size).mean(axis=1)
        x_coords = torch.arange(0, trim_len, window_size)
    else:
        importance_downsampled = importance.cpu().numpy()
        x_coords = torch.arange(seq_len)

    top_k = 5
    top_positions = importance.topk(min(top_k, len(importance))).indices

    with publication_style():  # stays active while drawing, so every font matches
        fig_imp, ax_imp = plt.subplots(figsize=(15, 4))
        ax_imp.fill_between(x_coords, 0, importance_downsampled, color=SIGNAL_COLORS["predicted"], linewidth=0)
        ax_imp.set_xlabel("Position")
        ax_imp.set_ylabel("Importance (sum of abs attributions)")
        ax_imp.set_title(f"Importance Track: {title}")
        for pos in top_positions[:5]:
            ax_imp.axvline(x=pos.item(), color=SIGNAL_COLORS["highlight"], alpha=0.6, linestyle="--", linewidth=0.8)
        fig_imp.tight_layout()

        if len(target_indices) == 1:
            imp_filename = f"importance_track_{i}.png"
        else:
            imp_filename = f"importance_track_seq{i}_target{target_str}.png"
        fig_imp.savefig(output_dir / imp_filename, dpi=dpi, bbox_inches="tight")
        plt.close(fig_imp)

    # Zoomed logo around most important position
    if len(importance) > 0:
        most_important_pos = top_positions[0].item()
        window_size = 200
        start_pos = max(0, most_important_pos - window_size // 2)
        end_pos = min(len(importance), most_important_pos + window_size // 2)

        # attributions[0] is channels-first (4, L); the logo takes (L, 4) of the zoomed window.
        fig_logo = plot_contribution_scores(
            attributions[0].cpu().numpy().T[start_pos:end_pos],
            start=start_pos,
            title=f"Zoomed Attributions: {start_pos}-{end_pos}\n{title}",
            ylabel="Attribution score",
            figsize=(12, 3),
        )

        if len(target_indices) == 1:
            logo_filename = f"attribution_logo_zoomed_{i}.png"
        else:
            logo_filename = f"attribution_logo_zoomed_seq{i}_target{target_str}.png"
        fig_logo.savefig(output_dir / logo_filename, dpi=dpi, bbox_inches="tight")
        plt.close(fig_logo)


def _save_aggregate_stats(all_attributions, target_indices, n, output_dir) -> None:
    """Save mean/std/max aggregates across targets."""
    logger.info("\nComputing aggregate statistics across targets...")
    for seq_idx in range(n):
        seq_attrs = [all_attributions[t][seq_idx] for t in target_indices if t in all_attributions]
        if seq_attrs:
            attr_stack = torch.stack(seq_attrs)
            torch.save(
                {
                    "mean": attr_stack.mean(dim=0),
                    "std": attr_stack.std(dim=0),
                    "max": attr_stack.max(dim=0).values,
                    "target_indices": target_indices,
                    "sequence_index": seq_idx,
                },
                output_dir / f"contributions_aggregate_seq{seq_idx}.pt",
            )
    logger.info(f"Saved aggregate statistics to {output_dir}")
