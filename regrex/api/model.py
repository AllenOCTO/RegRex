"""Public Model declarations; construction happens per run (see ``_model_declaration``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ._config_context import _capture_config_context
from ._contracts import _OMITTED, _Omitted, _unsupported

if TYPE_CHECKING:
    from regrex.models.base import BaseModel

    from ._model_declaration import _Declaration
    from .data import Data


class Model:
    """Describe a configured model or borrow an existing BaseModel.

    Ordinary ``Model(config, ...)`` declarations stay unbuilt: declaring and reading
    properties compose local configs and check paths only, never instantiating a
    factory, loading weights or using the network. Each run builds a fresh, seeded
    module; ``module`` access on a declaration fails rather than construct one.
    Explicit ``from_checkpoint`` loading may materialize a model before a run.
    Only ``from_module`` borrows a live module for in-place training; construction
    and preview never copy, move or adapt it. Checkpoint-backed models rebuild
    from their saved checkpoint for each run, leaving earlier results and folds
    unchanged, including when chaining with ``result.model``.
    Named declarations capture ``config_dirs`` using ``set_config_dirs`` semantics.
    ``from_checkpoint`` and ``from_module`` still raise ``NotImplementedError``.
    """

    def __init__(
        self,
        config: str,
        *,
        data: Data | None = None,
        checkpoint: str | Path | Mapping[str, object] | None = None,
        head: str | Mapping[str, object] | None = None,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
        **config_params: object,
    ) -> None:
        """Declare a model config name, never interpret it as a checkpoint path.

        Single-species ``data`` fills ``input_length`` and ``target_names``; an explicit
        value that differs from the Data raises. Multi-species Data raises: select one
        species first. Fixed architecture/checkpoint dimensions are checked, not
        overwritten; every known geometry rule is checked here, in one message.
        Checkpoint weights initialize the model; this is not training-state resume.
        A checkpoint string resolves at each run through the model zoo, then
        ``checkpoint/`` configs, then ``s3://`` URIs (by scheme), then Hugging Face,
        then local paths; declaring classifies it locally and never probes Hugging
        Face. Only a confirmed no-match advances to the next source; config,
        download and loading failures propagate. A ``Path`` is always a local file
        and a mapping is an inline ``conf/checkpoint/`` loader descriptor. With a
        checkpoint, only geometry parameters are accepted. ``head`` names a
        ``conf/head/`` config or gives one inline; it is sized from the Data.

        Raises:
            ValueError: Unknown config/head name, Data conflict, multi-species Data,
                a geometry rule violation, or a checkpoint with a model config that
                declares no model class.
            TypeError: A parameter the model config does not declare, a Data-filled
                value its target has no parameter for, an explicit ``None`` for a
                geometry or Data-filled parameter (omit it to keep the config value),
                or a non-geometry parameter with a checkpoint.
            FileNotFoundError: An explicit local checkpoint path does not exist.
        """
        from ._model_declaration import _declare

        self._declaration: _Declaration = _declare(
            config,
            data=data,
            checkpoint=checkpoint,
            head=head,
            context=_capture_config_context(config_dirs),
            config_params=config_params,
        )

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> Model:
        """Materialize an exportable model from a checkpoint without another training run.

        Architecture and configuration provenance are preserved. An unmodified
        checkpoint-backed model remains exportable; changing its live weights
        requires persistence before those changes can be exported. Each run
        rebuilds from the saved checkpoint instead of training this instance.
        Runner-written checkpoints carry the full resolved run config and small
        provenance block, exposed as ``training_config`` and ``provenance``
        without repurposing ``Model.config``. Older checkpoints may omit this
        metadata; experiments must receive missing information explicitly.
        Loading happens in this call; only training is deferred to a run.
        """
        _unsupported("Model.from_checkpoint")

    @classmethod
    def from_module(cls, module: BaseModel) -> Model:
        """Borrow a BaseModel unchanged; the resulting live wrapper is not exportable."""
        _unsupported("Model.from_module")

    @property
    def module(self) -> BaseModel:
        """Return the actual live module, or fail explicitly if not yet materialized.

        Raises:
            RuntimeError: This is a declaration; each run builds its own module.
        """
        from ._model_declaration import _fail

        _fail(
            RuntimeError,
            f"{self._declaration.describe()} is a declaration with no live module; each run builds a fresh one. "
            "Use Model.from_checkpoint(...) or Model.from_module(...) for a live module.",
        )

    @property
    def config(self) -> Mapping[str, object]:
        """Return ``{"model", "checkpoint", "head"}`` with filled and resolved values, as a copy.

        ``model`` records Data-filled values for a config-only model; with a checkpoint
        it names the architecture plus explicit geometry. ``checkpoint`` is
        ``{"reference", "kind"}`` or ``None``; ``head`` has ``auto`` values resolved
        once the length is known, or is ``None``.
        """
        from ._model_declaration import _config

        return _config(self._declaration)

    @property
    def training_config(self) -> Mapping[str, object] | None:
        """Return the saved complete run config, or None if checkpoint metadata is absent.

        Always ``None`` for a new declaration.
        """
        return None

    @property
    def provenance(self) -> Mapping[str, object] | None:
        """Return saved checkpoint provenance, or None if that metadata is absent.

        Always ``None`` for a new declaration.
        """
        return None

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Return output track names using the BaseModel single/multi-species convention.

        Raises:
            ValueError: Filled from Data that was not given, or saved in a checkpoint
                used without a head (known after loading).
        """
        from ._model_declaration import _get

        return _get(self._declaration, "target_names")

    @property
    def input_length(self) -> int:
        """Return the input length: the Data's, else the configured one.

        Raises:
            ValueError: Fixed by a checkpoint (known after loading), or taken from
                Data that was not given by a head at a cut point.
        """
        from ._model_declaration import _get

        return _get(self._declaration, "input_length")

    @property
    def input_length_fixed(self) -> bool:
        """``True`` when a checkpoint's length is kept; ``False`` when Data supplies it."""
        return self._declaration.checkpoint is not None and not self._declaration.at_cut_point

    @property
    def bin_size(self) -> int:
        """Return base pairs per output bin (``1`` for a head at a cut point)."""
        from ._model_declaration import _get

        return _get(self._declaration, "bin_size")

    @property
    def output_bins(self) -> int:
        """Return the configured number of output bins (``1`` for a head at a cut point)."""
        from ._model_declaration import _get

        return _get(self._declaration, "output_bins")

    @property
    def output_geometry(self) -> Literal["scalar", "profile"]:
        """Return declared output geometry for compatibility checks."""
        from ._model_declaration import _get

        return _get(self._declaration, "output_geometry")

    @property
    def supported_heads(self) -> tuple[str, ...]:
        """Return the ``conf/head/`` configs whose head class accepts this architecture."""
        from ._model_declaration import _supported_heads

        return _supported_heads(self._declaration.model_class, self._declaration.context)

    def _preview(self) -> Mapping[str, object]:
        """Describe the declaration offline, with each value's source (for experiment previews)."""
        from ._model_declaration import _preview

        return _preview(self._declaration)

    def _build(self, *, seed: int) -> BaseModel:
        """Build a fresh module for one run under *seed*; the declaration is unchanged."""
        from ._model_declaration import _materialize

        return _materialize(self._declaration, seed=seed)
