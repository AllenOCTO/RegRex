"""Model card generation for HuggingFace Hub uploads."""

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def generate_model_card(
    checkpoint_path: str | Path,
    repo_id: str,
    *,
    description: str | None = None,
    tags: list[str] | None = None,
    metrics: dict[str, float] | None = None,
) -> str:
    """Generate a minimal HuggingFace model card from checkpoint hyperparameters.

    Extracts architecture, target names, and training metadata from the
    Lightning checkpoint's ``hyper_parameters`` dict.

    Parameters
    ----------
    checkpoint_path : str or Path
        Path to the Lightning ``.ckpt`` file.
    repo_id : str
        HuggingFace repository ID (e.g. ``"org/model-name"``).
    description : str or None
        Optional model description to include in the card.
    tags : list of str or None
        Additional tags for the model card metadata.
    metrics : dict of str to float or None
        Training/validation metrics to include in the card.

    Returns
    -------
    str
        Markdown content for the model card (README.md).
    """

    checkpoint_path = Path(checkpoint_path)
    hparams = _extract_hyperparameters(checkpoint_path)

    architecture = _get_architecture(hparams)
    target_names = hparams.get("target_names", [])
    species = hparams.get("species", "unknown")

    all_tags = ["pytorch", "lightning", "genomics", "enhancer-designer"]
    if tags:
        all_tags.extend(tags)
    if architecture:
        all_tags.append(architecture)

    # Build YAML frontmatter
    lines = ["---"]
    lines.append("library_name: enhancer-designer")
    lines.append(f"tags: {all_tags}")
    lines.append("---")
    lines.append("")
    lines.append(f"# {repo_id}")
    lines.append("")

    if description:
        lines.append(description)
        lines.append("")

    lines.append("## Model Details")
    lines.append("")
    if architecture:
        lines.append(f"- **Architecture:** {architecture}")
    lines.append(f"- **Species:** {species}")
    lines.append(f"- **Number of tracks:** {len(target_names)}")
    lines.append("- **Framework:** PyTorch Lightning")
    lines.append("- **Checkpoint format:** Lightning .ckpt")
    lines.append("")

    if target_names:
        lines.append("## Target Tracks")
        lines.append("")
        if len(target_names) <= 20:
            for name in target_names:
                lines.append(f"- {name}")
        else:
            for name in target_names[:10]:
                lines.append(f"- {name}")
            lines.append(f"- ... ({len(target_names) - 10} more)")
        lines.append("")

    if metrics:
        from enhancerdesigner.hub.metrics import classify_metrics

        aggregate, per_track = classify_metrics(metrics)

        if aggregate:
            lines.append("## Metrics")
            lines.append("")
            lines.append("| Metric | Value |")
            lines.append("|--------|-------|")
            for key, value in sorted(aggregate.items()):
                if isinstance(value, float):
                    lines.append(f"| {key} | {value:.4f} |")
                else:
                    lines.append(f"| {key} | {value} |")
            lines.append("")

        if per_track:
            lines.append("<details>")
            lines.append("<summary>Per-track metrics</summary>")
            lines.append("")
            lines.append("| Metric | Value |")
            lines.append("|--------|-------|")
            for key, value in sorted(per_track.items()):
                if isinstance(value, float):
                    lines.append(f"| {key} | {value:.4f} |")
                else:
                    lines.append(f"| {key} | {value} |")
            lines.append("")
            lines.append("</details>")
            lines.append("")

    lines.append("## Usage")
    lines.append("")
    lines.append("```python")
    lines.append("from enhancerdesigner.models import load_model")
    lines.append("")
    lines.append(f'model = load_model("{repo_id}")')
    lines.append("```")
    lines.append("")

    return "\n".join(lines)


def _extract_hyperparameters(checkpoint_path: Path) -> dict[str, Any]:
    """Load hyperparameters from a Lightning checkpoint.

    Parameters
    ----------
    checkpoint_path : Path
        Path to the ``.ckpt`` file.

    Returns
    -------
    dict
        The ``hyper_parameters`` dict from the checkpoint, or empty dict
        if not found.
    """
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return checkpoint.get("hyper_parameters", {})


def _get_architecture(hparams: dict[str, Any]) -> str | None:
    """Extract architecture name from checkpoint hyperparameters.

    Looks for ``model_config._target_`` and extracts the class/function name.

    Parameters
    ----------
    hparams : dict
        Hyperparameters dict from a Lightning checkpoint.

    Returns
    -------
    str or None
        Architecture identifier, or None if not found.
    """
    model_config = hparams.get("model_config", {})
    if isinstance(model_config, dict):
        target = model_config.get("_target_", "")
    else:
        # OmegaConf DictConfig from checkpoint
        target = getattr(model_config, "_target_", "") or ""

    if target:
        # e.g. "enhancerdesigner.models.enformer.create_enformer" -> "enformer"
        parts = target.rsplit(".", 1)
        if len(parts) == 2:
            module_path = parts[0]
            # Extract architecture from module path
            module_parts = module_path.split(".")
            for part in reversed(module_parts):
                if part not in ("models", "enhancerdesigner", "create"):
                    return part
    return None
