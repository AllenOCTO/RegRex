"""Private live Model state: one declaration or module per instance, materialized at most once.

A :class:`_ModelState` has one of three origins:

- ``"declaration"`` — a :class:`~regrex.models._model_declaration._Declaration` that
  stays unbuilt until :meth:`_ModelState.materialize` builds it once under a seed;
- ``"checkpoint"`` — a module loaded by :meth:`_ModelState.from_checkpoint` through the
  shared resolver and loaders;
- ``"module"`` — a caller's :class:`~regrex.models.base.BaseModel`, borrowed as is by
  :meth:`_ModelState.from_module`.

Once a module exists, :meth:`_ModelState.materialize` returns that exact object for any
seed: it never rebuilds, reloads, reseeds, copies or moves it. :meth:`_ModelState.replay`
reports whether the current weights can be reproduced from a recipe (the declaration
config and seed, or the checkpoint reference). It compares a per-tensor SHA-256 digest of
every parameter and persistent buffer against the digest taken when the module was
built or loaded, so in-place edits made through any path are detected, not only edits a
wrapper could observe. Digests run only at materialization/loading and in
:meth:`_ModelState.replay`, never on property access, preview or forward.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

import torch

from regrex._config import _ConfigContext
from regrex.models._checkpoint_reference import (
    CheckpointSource,
    _check_checkpoint_source,
    _load_checkpoint_reference,
    _resolve_checkpoint_reference,
)
from regrex.models._model_declaration import (
    PROPERTIES,
    _config,
    _Declaration,
    _fail,
    _materialize,
    _preview,
    _resolve,
    _supported_heads,
    _Value,
)
from regrex.models.base import BaseModel, resolve_output_geometry
from regrex.models.head_builder import check_model_geometry

_Origin = Literal["declaration", "checkpoint", "module"]


@dataclass(frozen=True)
class _Replay:
    """Whether the current model can be reproduced, and from what.

    ``recipe`` is ``{"origin", "config", "seed"}``: the declaration config and the seed
    that initialized it (``None`` while unbuilt: the run supplies it), or the
    checkpoint config with ``seed=None``. When the current weights cannot be
    reproduced, ``recipe`` is ``None`` and ``reason`` says why and what to do.
    """

    recipe: Mapping[str, Any] | None
    reason: str | None = None


def tensor_digest(tensor: torch.Tensor) -> str:
    """Return a SHA-256 digest of one tensor's dtype, shape and raw bytes.

    Hashing the bytes rather than a numpy view of the values is what makes every
    dtype a model can hold work: ``bfloat16`` has no numpy equivalent and would
    otherwise raise. The digest is independent of device and of autograd version
    counters, so the same weights hash the same wherever they are.

    This is the one place that decides when two tensors are the same tensor; the
    run record digests configuration values through it for the same reason.
    """
    data = tensor.detach().to("cpu").contiguous()
    hasher = hashlib.sha256(f"{data.dtype}{tuple(data.shape)}".encode())
    hasher.update(data.reshape(-1).view(torch.uint8).numpy())
    return hasher.hexdigest()


def _state_digest(module: BaseModel) -> dict[str, str]:
    """Return a SHA-256 digest of each parameter and persistent buffer, by state-dict name.

    See :func:`tensor_digest` for what each digest covers. Tensors are copied to the
    host one at a time.
    """
    return {name: tensor_digest(tensor) for name, tensor in module.state_dict(keep_vars=True).items()}


def state_fingerprint(module: BaseModel) -> str:
    """Return one short digest of a module's whole state, for recording which oracle ran.

    Built from :func:`_state_digest`, so every dtype a model can hold is covered:
    hashing the raw bytes directly through numpy rejects ``bfloat16``, which has no
    numpy equivalent, and a run should not fail over how its provenance is computed.
    """
    combined = hashlib.sha256()
    for name, digest in sorted(_state_digest(module).items()):
        combined.update(name.encode("utf-8"))
        combined.update(digest.encode("ascii"))
    return combined.hexdigest()[:16]


class _ModelState:
    """Instance-owned Model state; see the module docstring.

    Use :meth:`declared`, :meth:`from_checkpoint` or :meth:`from_module` to create one.
    """

    def __init__(
        self,
        origin: _Origin,
        *,
        declaration: _Declaration | None = None,
        module: BaseModel | None = None,
        checkpoint: Mapping[str, Any] | None = None,
        context: _ConfigContext,
    ) -> None:
        self.origin = origin
        self.declaration = declaration
        self.context = context
        self._module = module
        self._checkpoint = checkpoint
        self._seed: int | None = None
        self._digest: dict[str, str] | None = None
        # The run metadata of the checkpoint a loaded module came from (``BaseModel.run_metadata``).
        self._run_metadata: dict[str, Any] | None = None

    @classmethod
    def declared(cls, declaration: _Declaration) -> _ModelState:
        """Hold an unbuilt *declaration*; nothing is built or loaded."""
        return cls("declaration", declaration=declaration, context=declaration.context)

    @classmethod
    def from_checkpoint(
        cls, reference: str | Path, *, checkpoint_source: CheckpointSource, context: _ConfigContext
    ) -> _ModelState:
        """Resolve and load *reference* now with the shared resolver and loaders.

        A ``Path`` is always local; a string follows *checkpoint_source* (``"auto"`` follows
        the order in :mod:`regrex.models._checkpoint_reference` and may probe Hugging Face). Resolution and loader errors propagate.
        """
        checkpoint_source = _check_checkpoint_source(checkpoint_source)
        if isinstance(reference, Path):
            if checkpoint_source not in ("auto", "local"):
                _fail(
                    ValueError,
                    f"checkpoint_source={checkpoint_source!r} cannot apply to a Path, which is always a local "
                    "file. Pass the reference as a string to read it from another source.",
                )
            resolved = _resolve_checkpoint_reference(str(reference), context, checkpoint_source="local")
        elif isinstance(reference, str):
            resolved = _resolve_checkpoint_reference(reference, context, checkpoint_source=checkpoint_source)
        else:
            _fail(TypeError, f"checkpoint must be a str or Path, got {type(reference).__name__}.")
        module = _load_checkpoint_reference(resolved)
        if not isinstance(module, BaseModel):
            _fail(TypeError, f"checkpoint loader returned {type(module).__name__}, not a BaseModel.")
        check_model_geometry(module)
        record = {"reference": resolved.location, "kind": resolved.kind, "checkpoint_source": checkpoint_source}
        state = cls("checkpoint", module=module, checkpoint=record, context=context)
        state._digest = _state_digest(module)
        saved = module.run_metadata
        state._run_metadata = None if saved is None else copy.deepcopy(dict(saved))
        return state

    @classmethod
    def from_module(cls, module: BaseModel, *, context: _ConfigContext) -> _ModelState:
        """Borrow *module* as is: it is not copied, moved, detached, reseeded or switched to another mode."""
        if not isinstance(module, BaseModel):
            _fail(TypeError, f"Model.from_module needs a BaseModel, got {type(module).__name__}.")
        check_model_geometry(module)
        return cls("module", module=module, context=context)

    # ------------------------------------------------------------------
    # Live module
    # ------------------------------------------------------------------
    @property
    def live(self) -> bool:
        """Whether a module exists (built, loaded or borrowed)."""
        return self._module is not None

    def describe(self) -> str:
        """Return a short spelling for messages."""
        if self.declaration is not None:
            return self.declaration.describe()
        if self.origin == "checkpoint":
            return f"Model.from_checkpoint({self._checkpoint['reference']!r})"
        return f"Model.from_module({type(self._module).__name__})"

    def module(self) -> BaseModel:
        """Return the live module, or raise ``RuntimeError`` for an unbuilt declaration (nothing is built)."""
        if self._module is None:
            _fail(
                RuntimeError,
                f"{self.describe()} is a declaration with no live module yet; it is built once, when an "
                "experiment first uses it. Use Model.from_checkpoint(...) or Model.from_module(...) for a "
                "live module now.",
            )
        return self._module

    def materialize(self, *, seed: int, declaration: _Declaration | None = None) -> BaseModel:
        """Build an unbuilt declaration once under *seed*; otherwise return the current module unchanged.

        Only the first successful call on a declaration builds (and records *seed*).
        Later calls, and every call on a loaded or borrowed module, return the same
        object with its current weights whatever *seed* and *declaration* are. A failed
        build leaves the declaration unbuilt. *declaration* is this declaration bound to
        Data (as Training binds it); when given, it is built and becomes this state's.
        """
        if isinstance(seed, bool) or not isinstance(seed, int):
            _fail(TypeError, f"seed must be an int, got {type(seed).__name__}.")
        if self._module is None:
            declaration = declaration or self.declaration
            module = _materialize(declaration, seed=seed)
            self._digest = _state_digest(module)
            self._module, self._seed, self.declaration = module, seed, declaration
        return self._module

    def adopt_checkpoint(self, path: Path, *, metadata: Mapping[str, Any] | None) -> None:
        """Describe the live module by the local RegRex checkpoint at *path* that holds its weights now.

        After a run restores its best checkpoint into the module, that file (not the
        config and seed, or the checkpoint the run started from) is what reproduces the
        module: the state becomes a loaded checkpoint, as ``Model.from_checkpoint(path)``
        would be, without loading another module. *metadata* is the run metadata block the
        file carries (``None`` when it carries none); it becomes the module's
        ``run_metadata`` too. A borrowed module stays borrowed, since its checkpoints record
        no architecture.
        """
        if self.origin == "module":
            return
        module = self.module()
        resolved = _resolve_checkpoint_reference(str(path), self.context, checkpoint_source="local")
        self.origin = "checkpoint"
        self.declaration = None
        self._checkpoint = {"reference": resolved.location, "kind": resolved.kind, "checkpoint_source": "local"}
        self._seed = None
        self._digest = _state_digest(module)
        self._run_metadata = None if metadata is None else copy.deepcopy(dict(metadata))
        module.run_metadata = None if metadata is None else copy.deepcopy(dict(metadata))
        from regrex.models.checkpoint_utils import clear_pretrained_load

        clear_pretrained_load(module)  # its weights are the checkpoint's, as after from_checkpoint

    @property
    def run_metadata(self) -> Mapping[str, Any] | None:
        """The run metadata block saved with a loaded checkpoint, or ``None``; a read-only deep copy."""
        return None if self._run_metadata is None else MappingProxyType(copy.deepcopy(self._run_metadata))

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def config(self) -> dict[str, Any]:
        """Return the declaration or checkpoint config as a copy; raise for a borrowed module."""
        if self.declaration is not None:
            return _config(self.declaration)
        if self.origin == "checkpoint":
            return {
                "model": None,
                "checkpoint": copy.deepcopy(dict(cast(Mapping, self._checkpoint))),
                "head": None,
                "output_tracks": None,
            }
        return _fail(
            ValueError,
            f"{self.describe()} borrows a live module and has no config to describe it. Save it as a "
            "checkpoint and load that with Model.from_checkpoint(...) to get a config.",
        )

    def value(self, name: str) -> _Value:
        """Return property *name* with its source, without raising or logging.

        A live module answers geometry and track names itself (source ``"module"``);
        ``output_geometry`` is scalar for cut-point heads and follows the backbone's
        constraints for output adapters, with the declaration used only as a fallback.
        An unbuilt declaration answers from its config (see ``_resolve``).
        """
        if self._module is None:
            return _resolve(self.declaration, name)
        if name != "output_geometry":
            return _Value(copy.deepcopy(getattr(self._module, name)), "module")
        geometry, source = resolve_output_geometry(self._module)
        if geometry is not None:
            return _Value(geometry, source)
        if self.declaration is not None:
            declared = _resolve(self.declaration, name)
            if declared.reason is None:
                return declared
        return _Value(
            None,
            "unresolved",
            f"{self.describe()}.output_geometry: {type(self._module).__name__} declares no ModelConstraints.",
        )

    def get(self, name: str) -> Any:
        """Return property *name*, raising its ``ValueError`` (logged) when it is not known."""
        resolved = self.value(name)
        if resolved.reason is not None:
            _fail(ValueError, resolved.reason)
        return resolved.value

    @property
    def input_length_fixed(self) -> bool:
        """Whether the input length is fixed: by a live module, or by a checkpoint's kept length."""
        if self._module is not None:
            return True
        declaration = self.declaration
        return declaration.checkpoint is not None and not declaration.at_cut_point

    def supported_heads(self) -> tuple[str, ...]:
        """Return the ``conf/head/`` configs whose head class accepts this architecture."""
        if self._module is not None:
            return _supported_heads(type(self._module), self.context)
        return _supported_heads(self.declaration.model_class, self.context)

    def preview(self) -> dict[str, Any]:
        """Describe the state offline: config, checkpoint, origin and each value with its source.

        Nothing is built, loaded, moved or hashed.
        """
        if self.declaration is not None:
            described = _preview(self.declaration)
        else:
            checkpoint = None
            if self.origin == "checkpoint":
                checkpoint = {**copy.deepcopy(dict(cast(Mapping, self._checkpoint))), "resolution": "loaded"}
            described = {
                "config": None if self.origin == "module" else self.config(),
                "checkpoint": checkpoint,
            }
        described["input_length_fixed"] = self.input_length_fixed
        described["values"] = {name: asdict(self.value(name)) for name in PROPERTIES}
        described["origin"] = self.origin
        described["live"] = self.live
        return described

    # ------------------------------------------------------------------
    # Replay
    # ------------------------------------------------------------------
    def replay(self) -> _Replay:
        """Report whether the current model can be reproduced from a recipe; nothing is changed or saved.

        An unbuilt declaration replays from its config (the run supplies the seed). A
        built declaration replays from its config and the seed that built it, and a
        loaded checkpoint from its reference, while every parameter and persistent
        buffer still matches the digest taken when it was built or loaded. A borrowed
        module never replays. This reads every weight once to compare digests.
        """
        if self.origin == "module":
            return _Replay(
                None,
                f"{self.describe()} borrows an unpersisted live module; save it as a checkpoint and use "
                "Model.from_checkpoint(...) to make it replayable.",
            )
        recipe = {"origin": self.origin, "config": self.config(), "seed": self._seed}
        if self._module is None:
            return _Replay(recipe)
        current = _state_digest(self._module)
        baseline = self._digest
        changed = sorted(name for name in baseline.keys() | current.keys() if baseline.get(name) != current.get(name))
        if not changed:
            return _Replay(recipe)
        start = "its config and seed" if self.origin == "declaration" else "its checkpoint"
        shown = ", ".join(changed[:10]) + (f" and {len(changed) - 10} more" if len(changed) > 10 else "")
        return _Replay(
            None,
            f"{self.describe()} has live weights that {start} no longer reproduce (changed, added or removed: "
            f"{shown}). Save the current weights as a checkpoint and use Model.from_checkpoint(...).",
        )
