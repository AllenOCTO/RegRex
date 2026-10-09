"""Public Model: a thin wrapper over core state in ``regrex.models._model_state``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from ._config_context import _capture_config_context
from ._contracts import _OMITTED, _Omitted

if TYPE_CHECKING:
    from regrex.models._checkpoint_reference import CheckpointSource
    from regrex.models._model_declaration import _DataFacts
    from regrex.models._model_state import _ModelState
    from regrex.models.base import BaseModel

    from .data import Data


class Model:
    """Describe a configured model, load a checkpoint or borrow an existing BaseModel.

    Ordinary ``Model(config, ...)`` declarations stay unbuilt: declaring and reading
    properties compose local configs and check paths only, never instantiating a
    factory, loading weights or using the network; ``module`` raises until then. The
    first experiment that uses a declaration builds it once under its seed; after that
    this Model owns that live module and every later use starts from its exact current
    weights, never rebuilding or reseeding it. Independent runs need separate Models.
    ``from_checkpoint`` loads a new live Model now; ``from_module`` borrows a live
    module without copying, moving or adapting it.
    Named declarations capture ``config_dirs`` using ``set_config_dirs`` semantics.
    """

    _state: _ModelState

    def __init__(
        self,
        config: str,
        *,
        data: Data | None = None,
        checkpoint: str | Path | Mapping[str, object] | None = None,
        checkpoint_source: CheckpointSource = "auto",
        head: str | Mapping[str, object] | None = None,
        output_tracks: Sequence[str] | None = None,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
        **config_params: object,
    ) -> None:
        """Declare a model config name, never interpret it as a checkpoint path.

        Single-species ``data`` fills ``input_length`` and ``target_names``; an explicit
        value that differs from the Data raises. Multi-species Data raises: select one
        species first. Fixed architecture/checkpoint dimensions are checked, not
        overwritten; every known geometry rule is checked here, in one message.
        Checkpoint weights initialize the model; this is not training-state resume.
        With ``checkpoint_source="auto"`` (the default) a checkpoint string resolves,
        when the model is built, through the model zoo, then ``checkpoint/`` configs,
        then ``s3://`` URIs (by scheme), then Hugging Face, then local paths; declaring
        classifies it locally and never probes Hugging Face. Only a confirmed no-match
        advances to the next source; config, download and loading failures propagate.
        Any other ``checkpoint_source`` (``"zoo"``, ``"config"``, ``"s3"``,
        ``"huggingface"``, ``"local"``) reads the string as that source only;
        ``"local"`` never contacts the Hub. A ``Path`` is always a local file and a
        mapping is an inline ``conf/checkpoint/`` loader descriptor. With a
        checkpoint, only geometry parameters are accepted. ``head`` names a
        ``conf/head/`` config or gives one inline; it is sized from the Data and
        initializes new output parameters while keeping the checkpoint's backbone
        (``"dilated_cnn_logits"`` for raw logits, also over an already-headed DilatedCNN
        checkpoint). ``output_tracks`` instead keeps learned outputs: an ordered list of
        names the checkpoint saved, whose weight rows and biases are copied in that order,
        keeping the output activation. It needs a DilatedCNN checkpoint with a linear
        output, saved track names and an element-wise output activation (``Softmax`` is
        rejected), excludes ``head`` and, with Data, must equal the Data's tracks. The
        names are checked when the checkpoint is loaded, never inferred from Data.

        Raises:
            ValueError: Unknown config/head name, Data conflict, multi-species Data,
                a geometry rule violation, ``output_tracks`` without a checkpoint, with
                ``head``, empty, repeated or unlike the Data's tracks, or not for a
                DilatedCNN, a checkpoint with a model config that
                declares no model class, an unknown ``checkpoint_source``, or one
                that the checkpoint does not fit or that contradicts a ``Path`` or
                mapping checkpoint.
            TypeError: A parameter the model config does not declare, a Data-filled
                value its target has no parameter for, an explicit ``None`` for a
                geometry or Data-filled parameter (omit it to keep the config value),
                a non-geometry parameter with a checkpoint, or ``checkpoint_source``
                without a checkpoint, or ``output_tracks`` that is not an ordered list of
                names.
            FileNotFoundError: An explicit local checkpoint path does not exist.
        """
        from regrex.models._model_declaration import _declare
        from regrex.models._model_state import _ModelState

        self._state = _ModelState.declared(
            _declare(
                config,
                data=_data_facts(data),
                checkpoint=checkpoint,
                checkpoint_source=checkpoint_source,
                head=head,
                output_tracks=output_tracks,
                context=_capture_config_context(config_dirs),
                config_params=config_params,
            )
        )

    @classmethod
    def _wrap(cls, state: _ModelState) -> Model:
        model = cls.__new__(cls)
        model._state = state
        return model

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, checkpoint_source: CheckpointSource = "auto") -> Model:
        """Load a checkpoint into a new live Model now, without another training run.

        The reference resolves as for ``Model(..., checkpoint=...)``: a ``Path`` is a
        local file, a string follows ``checkpoint_source`` (``"auto"`` may probe
        Hugging Face; ``"local"`` never does). The architecture comes from the
        checkpoint. Each call loads another module; the result's ``config`` records
        the resolved reference and stays replayable while its weights are unchanged.
        ``training_config`` and ``provenance`` are ``None`` when the checkpoint stores
        no run config or provenance. Resolution and loader errors propagate.
        """
        from regrex.models._model_state import _ModelState

        return cls._wrap(
            _ModelState.from_checkpoint(
                path, checkpoint_source=checkpoint_source, context=_capture_config_context(_OMITTED)
            )
        )

    @classmethod
    def from_module(cls, module: BaseModel) -> Model:
        """Borrow *module* as is; the Model is live but not replayable.

        The module is not copied, moved, detached, reseeded or switched to another
        mode; an experiment that uses the Model trains that same object.
        """
        from regrex.models._model_state import _ModelState

        return cls._wrap(_ModelState.from_module(module, context=_capture_config_context(_OMITTED)))

    @property
    def module(self) -> BaseModel:
        """Return the actual live module, or fail explicitly if not yet materialized.

        Raises:
            RuntimeError: An unbuilt declaration; nothing is built by this access.
        """
        return self._state.module()

    @property
    def config(self) -> Mapping[str, object]:
        """Return ``{"model", "checkpoint", "head", "output_tracks"}`` with filled and resolved values, as a copy.

        ``model`` records Data-filled values for a config-only model; with a checkpoint
        it names the architecture plus explicit geometry, and it is ``None`` for
        ``from_checkpoint``. ``checkpoint`` is ``{"reference", "kind",
        "checkpoint_source"}`` or ``None``; ``head`` has ``auto`` values resolved once
        the length is known, or is ``None``; ``output_tracks`` is the requested list or ``None``. A config describes the declaration or
        checkpoint, not edits made to the live module since.

        Raises:
            ValueError: A borrowed ``from_module`` Model has no config.
        """
        return self._state.config()

    @property
    def training_config(self) -> Mapping[str, object] | None:
        """Return the complete resolved run config saved with the checkpoint, or None if none was saved.

        Every checkpoint the training runner writes carries it (see
        :mod:`regrex.training.run_metadata`); it is read when the checkpoint is loaded, and a
        Model that ``Training.run`` trained holds its best checkpoint's. ``None`` for
        declarations, borrowed modules and checkpoints written without it. Each read returns a
        read-only copy: editing it does not change what later reads report.
        """
        saved = self._state.run_metadata
        return None if saved is None else MappingProxyType(dict(saved["training_config"]))

    @property
    def provenance(self) -> Mapping[str, object] | None:
        """Return the provenance saved with the checkpoint, or None if none was saved (see ``training_config``).

        Versions (regrex, torch, lightning, git commit), seed, accelerator, devices, precision
        and the data identity (store path, species and its digest), plus what the run started
        from when the API wrote it.
        """
        saved = self._state.run_metadata
        return None if saved is None else MappingProxyType(dict(saved["provenance"]))

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Return output track names using the BaseModel single/multi-species convention.

        Requested ``output_tracks`` are reported before loading; the checkpoint confirms them.

        Raises:
            ValueError: Filled from Data that was not given, or saved in a checkpoint
                used without a head or ``output_tracks`` (known after loading).
        """
        return self._state.get("target_names")

    @property
    def input_length(self) -> int:
        """Return the input length: the live module's, else the Data's, else the configured one.

        Raises:
            ValueError: Fixed by a checkpoint (known after loading), or taken from
                Data that was not given by a head at a cut point.
        """
        return self._state.get("input_length")

    @property
    def input_length_fixed(self) -> bool:
        """``True`` when a live module or a checkpoint's kept length fixes it; ``False`` when Data supplies it."""
        return self._state.input_length_fixed

    @property
    def bin_size(self) -> int:
        """Return base pairs per output bin (``1`` for a head at a cut point)."""
        return self._state.get("bin_size")

    @property
    def output_bins(self) -> int:
        """Return the number of output bins (``1`` for a head at a cut point)."""
        return self._state.get("output_bins")

    @property
    def output_geometry(self) -> Literal["scalar", "profile"]:
        """Return declared output geometry for compatibility checks."""
        return self._state.get("output_geometry")

    @property
    def supported_heads(self) -> tuple[str, ...]:
        """Return the ``conf/head/`` configs whose head class accepts this architecture."""
        return self._state.supported_heads()

    def _preview(self) -> Mapping[str, object]:
        """Describe the Model offline, with each value's source (for experiment previews)."""
        return self._state.preview()

    def _build(self, *, seed: int) -> BaseModel:
        """Return the live module, building an unbuilt declaration once under *seed* first.

        A live Model returns the same module with its current weights for any seed.
        """
        return self._state.materialize(seed=seed)


def _data_facts(data: Data | None) -> _DataFacts | None:
    """Return the single-species facts a declaration fills from, or raise for multi-species Data."""
    from regrex.models._model_declaration import _DataFacts, _fail

    if data is None:
        return None
    species = data.species
    if len(species) != 1:
        _fail(
            ValueError,
            f"Model supports one species for now; this Data has species {list(species)}. "
            f"Select one: data.select(species={species[0]!r}).",
        )
    return _DataFacts(species[0], tuple(str(track) for track in data.tracks["track_id"]), data.input_length)
