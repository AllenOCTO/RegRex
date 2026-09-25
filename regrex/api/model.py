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
    Live modules are borrowed, never implicitly copied, moved or adapted during
    construction or preview. Execution may train/mutate that same instance.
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
        """
        _unsupported("Model")

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> Model:
        """Materialize an exportable model from a checkpoint without another training run.

        Architecture and configuration provenance are preserved. An unmodified
        checkpoint-backed model remains exportable; changing its live weights
        requires persistence before those changes can be exported. Runtime
        loading is deferred in this contract-only scaffold.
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
