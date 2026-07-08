"""Model card generation for HuggingFace Hub uploads."""

import logging
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader

logger = logging.getLogger(__name__)


def _format_metric_value(value: float | int) -> str:
    """Format a metric value for display in the model card table.

    Parameters
    ----------
    value : float or int
        Numeric metric value.

    Returns
    -------
    str
        ``"%.4f"``-formatted string for floats, plain string for integers.
    """
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def generate_model_card(
    checkpoint_path: str | Path,
    repo_id: str,
    *,
    description: str | None = None,
    tags: list[str] | None = None,
    metrics: dict[str, float] | None = None,
    license: str | None = None,  # noqa: A002 — matches the HuggingFace card-metadata field name
    license_name: str | None = None,
    license_link: str | None = None,
) -> str:
    """Generate a minimal HuggingFace model card from checkpoint hyperparameters.

    Extracts architecture, target names, and training metadata from the
    Lightning checkpoint's ``hyper_parameters`` dict and renders them with a
    Jinja2 template located at ``regrex/hub/templates/model_card.md.j2``.

    Parameters
    ----------
    checkpoint_path : str or Path
        Path to the Lightning ``.ckpt`` file.
    repo_id : str
        HuggingFace repository ID (e.g. ``"org/model-name"``).
    description : str or None
        Optional model description to include in the card.
    tags : list of str or None
        Additional tags for the model card metadata. Values are emitted as
        bare YAML scalars, so avoid characters that break YAML block sequences:
        ``[``, ``{``, ``&``, ``*``, ``!``, and leading ``#``. Alphanumeric
        strings and ``language:en``-style colon tags are safe.
    metrics : dict of str to float or None
        Training/validation metrics to include in the card.
    license : str or None
        SPDX identifier or ``"other"`` for a custom license, emitted as the
        ``license`` card-metadata field. For a custom license, set this to
        ``"other"`` and provide ``license_name``/``license_link``.
    license_name : str or None
        Human-readable license name, required by HuggingFace when
        ``license="other"``.
    license_link : str or None
        Link to the license text (a repo-relative filename such as ``"LICENSE"``
        or a URL), used with ``license="other"``.

    Returns
    -------
    str
        Markdown content for the model card (README.md).
    """
    checkpoint_path = Path(checkpoint_path)
    hparams = _extract_hyperparameters(checkpoint_path)

    architecture = _get_architecture(hparams)
    target_names = hparams.get("target_names", [])
    # ``species`` may be stored as a scalar (Enformer checkpoints) or a list
    # (DilatedCNN checkpoints); render it as a readable comma-joined string either way.
    species = hparams.get("species", "unknown")
    if isinstance(species, (list, tuple)):
        species = ", ".join(str(s) for s in species) or "unknown"

    all_tags = ["pytorch", "lightning", "genomics", "regrex"]
    if tags:
        all_tags.extend(tags)
    if architecture:
        all_tags.append(architecture)

    aggregate_metrics: dict[str, float | int] = {}
    per_track_metrics: dict[str, float | int] = {}
    if metrics:
        from regrex.hub.metrics import classify_metrics

        aggregate_metrics, per_track_metrics = classify_metrics(metrics)

    env = Environment(
        loader=PackageLoader("regrex.hub", "templates"),
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        # autoescape is intentionally disabled: the output is Markdown, not HTML.
        # HTML escaping would corrupt values containing <, >, or & characters.
        autoescape=False,
    )
    env.filters["format_metric_value"] = _format_metric_value

    template = env.get_template("model_card.md.j2")
    return template.render(
        repo_id=repo_id,
        all_tags=all_tags,
        description=description,
        license=license,
        license_name=license_name,
        license_link=license_link,
        architecture=architecture,
        species=species,
        target_names=target_names,
        aggregate_metrics=aggregate_metrics,
        per_track_metrics=per_track_metrics,
    )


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
        # e.g. "regrex.models.enformer.create_enformer" -> "enformer"
        parts = target.rsplit(".", 1)
        if len(parts) == 2:
            module_path = parts[0]
            # Extract architecture from module path
            module_parts = module_path.split(".")
            for part in reversed(module_parts):
                if part not in ("models", "regrex", "create"):
                    return part
    return None
