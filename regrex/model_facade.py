"""Interactive single-model facade: ``RegRexModel`` and ``regrex.load(...)``.

This is the "single loaded model, in-memory, no artifacts" access mode described in
the experiment design plan, as opposed to the config-driven ``*Experiment`` classes
under :mod:`regrex.experiments`. Both modes call the same scientific implementation:
``RegRexModel.predict`` and ``InferenceExperiment.run`` both delegate to
:func:`regrex.models.prediction.predict_sequences`, so results are identical for the
same model/sequences/seed.

``load()`` delegates exclusively to :func:`regrex.models.model_zoo.load_model`; no
second model-resolution path is introduced here.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import torch

from regrex.data.base import BaseSequenceData
from regrex.models.base import BaseModel
from regrex.models.prediction import PredictionResult, predict_sequences


class RegRexModel:
    """Lightweight interactive wrapper around a loaded :class:`BaseModel`.

    Composition, not subclassing: ``RegRexModel`` does not implement the
    :class:`BaseModel` interface (no ``forward``/``forward_onehot``) and cannot be
    used where a ``BaseModel`` is required. It wraps an already-loaded model and
    exposes a smaller, notebook-friendly surface -- read-only geometry properties
    plus :meth:`predict`.
    """

    def __init__(self, model: BaseModel) -> None:
        self.model = model

    def __repr__(self) -> str:
        return f"RegRexModel({type(self.model).__name__}, input_length={self.model.input_length})"

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Ordered track names for the wrapped model (see ``BaseModel.target_names``)."""
        return self.model.target_names

    @property
    def input_length(self) -> int:
        """Required input sequence length ``L`` of the wrapped model."""
        return self.model.input_length

    @property
    def bin_size(self) -> int:
        """Base pairs per output bin of the wrapped model."""
        return self.model.bin_size

    @property
    def output_bins(self) -> int:
        """Number of output bins of the wrapped model."""
        return self.model.output_bins

    def predict(
        self,
        sequences: BaseSequenceData | torch.Tensor | Sequence[str],
        *,
        batch_size: int = 8,
        species: str | None = None,
        device: str | torch.device | None = None,
        show_progress: bool = False,
    ) -> PredictionResult:
        """Predict over ``sequences`` with the wrapped model.

        Delegates entirely to :func:`regrex.models.prediction.predict_sequences`;
        see that function for the full argument and return-value contract.

        Args:
            sequences: Sequence container, integer-encoded tensor ``(N, L)``, or DNA
                strings.
            batch_size: Number of sequences per forward pass.
            species: Species head for multi-species models.
            device: Optional device to move the model to before predicting.
            show_progress: Whether to display a progress bar while batching.

        Returns:
            A :class:`~regrex.models.prediction.PredictionResult`.
        """
        return predict_sequences(
            self.model,
            sequences,
            batch_size=batch_size,
            species=species,
            device=device,
            show_progress=show_progress,
        )


def load(
    name: str,
    *,
    device: str | None = None,
    mode: Literal["eval", "train"] = "eval",
    cache_dir: str | Path | None = None,
    registry_path: Path | None = None,
    s3_kwargs: dict | None = None,
    hf_token: str | None = None,
) -> RegRexModel:
    """Load a model by name and wrap it as an interactive :class:`RegRexModel`.

    Delegates exclusively to :func:`regrex.models.model_zoo.load_model`: registered
    model names, ``s3://`` URIs, local ``.ckpt`` paths, and HuggingFace repo ids are
    all resolved there. This function adds no model-resolution logic of its own; see
    ``load_model`` for the full parameter contract.

    Args:
        name: Registered model name, ``s3://`` URI, local ``.ckpt`` path, or
            HuggingFace repo id.
        device: Map checkpoint weights to this device (e.g. ``"cpu"``, ``"cuda:0"``).
        mode: ``"eval"`` (default) for inference, or ``"train"`` to continue training.
        cache_dir: Local directory for caching downloaded checkpoints.
        registry_path: Override the default YAML registry file.
        s3_kwargs: Extra keyword arguments forwarded to the S3 client.
        hf_token: HuggingFace Hub token for accessing private models.

    Returns:
        A :class:`RegRexModel` wrapping the loaded model.
    """
    from regrex.models.model_zoo import load_model

    model = load_model(
        name,
        device=device,
        mode=mode,
        cache_dir=cache_dir,
        registry_path=registry_path,
        s3_kwargs=s3_kwargs,
        hf_token=hf_token,
    )
    return RegRexModel(model)
