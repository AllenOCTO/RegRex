"""Interactive single-model facade: ``RegRexModel`` and ``regrex.load(...)``.

This is the in-memory, artifact-free access mode described in the experiment design
plan. Each task method delegates to the same pure compute core as its corresponding
config-driven experiment, so both access modes preserve the same scientific behavior.

``load()`` delegates exclusively to :func:`regrex.models.model_zoo.load_model`; no
second model-resolution path is introduced here.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch

from regrex.data.base import BaseSequenceData
from regrex.inference_tasks.variant_effects import VariantEffectResult, predict_variants
from regrex.interpretation import contribution_scores
from regrex.models.base import BaseModel
from regrex.models.prediction import PredictionResult, predict_sequences
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.data.variant_data import VariantData

logger = setup_logger(__name__)


class RegRexModel:
    """Lightweight interactive wrapper around a loaded :class:`BaseModel`.

    Composition, not subclassing: ``RegRexModel`` does not implement the
    :class:`BaseModel` interface and cannot be used where a ``BaseModel`` is required.
    """

    def __init__(self, model: BaseModel) -> None:
        self.model = model

    def __repr__(self) -> str:
        return f"RegRexModel({type(self.model).__name__}, input_length={self.model.input_length})"

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Ordered track names for the wrapped model."""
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
        """Predict over sequences through the shared plain-prediction compute core."""
        return predict_sequences(
            self.model,
            sequences,
            batch_size=batch_size,
            species=species,
            device=device,
            show_progress=show_progress,
        )

    def predict_variants(
        self,
        variants: VariantData,
        *,
        target_indices: Sequence[int] | None = None,
        batch_size: int = 32,
        device: str | torch.device | None = None,
        species: str | None = None,
    ) -> VariantEffectResult:
        """Predict effect deltas through the shared variant-effect compute core."""
        return predict_variants(
            self.model,
            variants,
            target_indices=target_indices,
            batch_size=batch_size,
            device=device,
            species=species,
        )

    def predict_variant(
        self,
        variant: VariantData,
        *,
        target_indices: Sequence[int] | None = None,
        device: str | torch.device | None = None,
        species: str | None = None,
    ) -> VariantEffectResult:
        """Predict one variant, requiring a single-row :class:`VariantData`."""
        if len(variant) != 1:
            msg = f"predict_variant expects exactly one variant, got {len(variant)}"
            logger.error(msg)
            raise ValueError(msg)
        return self.predict_variants(
            variant,
            target_indices=target_indices,
            batch_size=1,
            device=device,
            species=species,
        )

    def contribution_scores(
        self,
        sequences: BaseSequenceData,
        *,
        target_idx: int | list[int] | None = None,
        method: str = "expected_integrated_grad",
        species: str | None = None,
        output_dir: str | Path | None = None,
        all_class_names: list[str] | None = None,
        batch_size: int | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Delegate contribution-score computation to the shared interpretation core."""
        return contribution_scores(
            self.model,
            sequences,
            target_idx=target_idx,
            method=method,
            species=species,
            output_dir=output_dir,
            all_class_names=all_class_names,
            batch_size=batch_size,
            **kwargs,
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
    """Load a model through ``load_model`` and wrap it for interactive use."""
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
