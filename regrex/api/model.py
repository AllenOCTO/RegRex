"""Declarative model and borrowed-module contracts, without construction logic."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ._contracts import _unsupported

if TYPE_CHECKING:
    from regrex.models.base import BaseModel

    from .data import Data


class Model:
    """Describe a configured model or borrow an existing BaseModel.

    Ordinary ``Model(config, ...)`` declarations remain unbuilt until seeded
    execution; their ``module`` access must fail rather than construct a model.
    Explicit ``from_checkpoint`` loading may materialize a model before a run.
    Only ``from_module`` borrows a live module for in-place training; construction
    and preview never copy, move or adapt it. Checkpoint-backed models rebuild
    from their saved checkpoint for each run, leaving earlier results and folds
    unchanged, including when chaining with ``result.model``.
    All operations currently raise NotImplementedError.
    """

    def __init__(
        self,
        config: str,
        *,
        data: Data | None = None,
        checkpoint: str | Path | Mapping[str, object] | None = None,
        head: str | Mapping[str, object] | None = None,
        **config_params: object,
    ) -> None:
        """Declare a model config name, never interpret it as a checkpoint path.

        Data supplies geometry only where the architecture permits variation;
        fixed architecture/checkpoint dimensions must instead be validated.
        Checkpoint weights initialize the model; this is not training-state resume.
        A checkpoint string resolves through ``checkpoint/`` configs, then
        Hugging Face, then local paths. Only a confirmed no-match advances to the
        next source; config, download and loading failures propagate.
        """
        _unsupported("Model")

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> Model:
        """Materialize an exportable model from a checkpoint without another training run.

        Architecture and configuration provenance are preserved. An unmodified
        checkpoint-backed model remains exportable; changing its live weights
        requires persistence before those changes can be exported. Each run
        rebuilds from the saved checkpoint instead of training this instance.
        Runner-written checkpoints carry the full resolved run config and small
        provenance block, both available from checkpoint-backed models without
        repurposing ``Model.config``. Older checkpoints may omit this metadata;
        experiments must receive missing information explicitly. Runtime loading
        and metadata accessor signatures are deferred.
        """
        _unsupported("Model.from_checkpoint")

    @classmethod
    def from_module(cls, module: BaseModel) -> Model:
        """Borrow a BaseModel unchanged; the resulting live wrapper is not exportable."""
        _unsupported("Model.from_module")

    @property
    def module(self) -> BaseModel:
        """Return the actual live module, or fail explicitly if not yet materialized."""
        _unsupported("Model.module")

    @property
    def config(self) -> Mapping[str, object]:
        """Return the model declaration with permitted data-derived geometry recorded."""
        _unsupported("Model.config")

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Return output track names using the BaseModel single/multi-species convention."""
        _unsupported("Model.target_names")

    @property
    def input_length(self) -> int:
        """Return the configured input length, even when the architecture permits variation."""
        _unsupported("Model.input_length")

    @property
    def input_length_fixed(self) -> bool:
        """Distinguish fixed architecture/checkpoint geometry from variable input length."""
        _unsupported("Model.input_length_fixed")

    @property
    def bin_size(self) -> int:
        """Return base pairs per output bin."""
        _unsupported("Model.bin_size")

    @property
    def output_bins(self) -> int:
        """Return the configured number of output bins."""
        _unsupported("Model.output_bins")

    @property
    def output_geometry(self) -> Literal["scalar", "profile"]:
        """Return declared output geometry for compatibility checks."""
        _unsupported("Model.output_geometry")

    @property
    def supported_heads(self) -> tuple[str, ...]:
        """Return the heads supported by the configured architecture."""
        _unsupported("Model.supported_heads")
