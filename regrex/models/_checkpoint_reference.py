"""Private checkpoint-string resolution and fresh model loading.

:func:`_resolve_checkpoint_reference` maps a checkpoint string to one source
without building anything; :func:`_load_checkpoint_reference` builds a new
:class:`~regrex.models.base.BaseModel` from that source with the existing
model-zoo leaf loaders. Sources are tried in this order, and the first match
is final:

1. **zoo** — a name in ``conf/checkpoint/zoo/aliases.yaml``;
2. **config** — a ``checkpoint/`` config option, e.g. ``enformer_official``;
3. **s3** — an ``s3://`` URI, selected by its scheme alone;
4. **huggingface** — a syntactically valid repo ID whose metadata probe succeeds;
5. **local** — an existing file after ``~`` expansion.

A zoo or config name therefore wins over a same-named file in the working
directory. Any error from the Hugging Face probe propagates, including
``RepositoryNotFoundError`` (a missing repo and a private repo without access
look the same), ``GatedRepoError``, authentication, 5xx, connection and offline
errors; resolution never falls through to a same-named local file on an
ambiguous answer. Bare and single-slash local spellings such as ``best.ckpt``
or ``checkpoints/best.ckpt`` are valid repo IDs and are probed first, so an
offline caller gets a network error for them. Spell local files as
``./best.ckpt`` or with an absolute path: these are not valid repo IDs and
skip the probe.

Once a source is selected, its composition, download and load errors
propagate; no other source is tried. A loader instantiated from a descriptor
raises its own exception, not Hydra's ``InstantiationException`` wrapper. A
Hugging Face probe failure, and a Hugging Face HTTP error while loading, keep
their type and carry a note (logged and attached with ``add_note``) naming the
reference and source that could not be reached, the likely causes and the
local-path spelling.

An optional :class:`~regrex._config._ConfigContext` adds captured external
config directories to the config lookup. A config reference keeps the context
it was found with, so loading composes from the same directories. The zoo index
stays bundled-only; without a context, lookup uses packaged configs as before.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from regrex.models.base import BaseModel
from regrex.models.model_zoo import (
    _CHECKPOINT_GROUP,
    DEFAULT_CACHE_DIR,
    _load_bundled_registry,
    _load_checkpoint_alias,
    _load_checkpoint_source,
    _load_local_checkpoint,
)
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex._config import _ConfigContext

logger = setup_logger(__name__)

_SourceKind = Literal["zoo", "config", "s3", "huggingface", "local"]


@dataclass(frozen=True)
class _CheckpointReference:
    """A resolved checkpoint source.

    ``location`` is the zoo name, ``checkpoint/`` config option, S3 URI,
    Hugging Face repo ID, or absolute local path, according to ``kind``.
    ``config_context`` is the explicit context a ``config`` reference was found
    with; loading reuses it. It is ``None`` for other kinds and no-context lookups.
    """

    kind: _SourceKind
    location: str
    config_context: "_ConfigContext | None" = None


def _resolve_checkpoint_reference(
    reference: str, config_context: "_ConfigContext | None" = None
) -> _CheckpointReference:
    """Select the source for *reference* without loading, instantiating or downloading.

    See the module docstring for the source order and the Hugging Face ambiguity
    rule. The optional Hugging Face metadata probe is this function's only
    network call. *config_context* only changes the ``checkpoint/`` config lookup.

    Raises
    ------
    FileNotFoundError
        If no source matches; the message lists each source and why it missed.
    ValueError, FileNotFoundError
        If the bundled zoo index or a descriptor it selects is malformed or missing,
        whatever *reference* is.
    huggingface_hub.errors.HfHubHTTPError, OSError
        Any Hugging Face probe failure, unchanged (see the module docstring).
    """
    from regrex._config import _group_options

    if reference in _load_bundled_registry():
        return _CheckpointReference("zoo", reference)
    if reference in _group_options(_CHECKPOINT_GROUP, config_context):
        return _CheckpointReference("config", reference, config_context)
    if reference.startswith("s3://"):
        return _CheckpointReference("s3", reference)

    from huggingface_hub.errors import HFValidationError
    from huggingface_hub.utils import validate_repo_id

    try:
        validate_repo_id(reference)
    except HFValidationError as exc:
        hf_reason = f"skipped, not a valid repo ID: {exc}"
    else:
        _probe_hf_repo(reference)
        return _CheckpointReference("huggingface", reference)

    local_path = Path(reference).expanduser().absolute()
    if local_path.is_file():
        return _CheckpointReference("local", str(local_path))

    msg = (
        f"No checkpoint source matches {reference!r}:\n"
        f"  - model zoo: not a zoo name\n"
        f"  - checkpoint config: not a {_CHECKPOINT_GROUP}/ config option\n"
        f"  - S3: no s3:// scheme\n"
        f"  - Hugging Face: {hf_reason}\n"
        f"  - local path: no file at {local_path}"
    )
    logger.error(msg)
    raise FileNotFoundError(msg)


def _probe_hf_repo(repo_id: str) -> None:
    """Confirm that *repo_id* is a Hugging Face model repo; every failure propagates."""
    from huggingface_hub import model_info

    from regrex.hub.auth import get_hf_token

    try:
        model_info(repo_id, token=get_hf_token())
    except Exception as exc:
        _note_unreachable(exc, repo_id, "huggingface")
        raise


def _note_unreachable(exc: BaseException, reference: str, source: str) -> None:
    """Log and attach reachability guidance to *exc* without changing its type."""
    note = (
        f"Checkpoint {reference!r} could not be reached from source {source!r} "
        f"({type(exc).__name__}); no other source is tried. Likely causes: a wrong name, "
        "no access to a gated or private repo, or missing credentials (set HF_TOKEN or run "
        f"`hf auth login`). For a local file, spell it './{reference}' or give an absolute path."
    )
    logger.error("%s Original error: %s", note, exc)
    exc.add_note(note)


def _load_checkpoint_reference(reference: _CheckpointReference) -> BaseModel:
    """Build a new model from *reference* with the existing leaf loaders.

    Every call constructs a fresh module; no model is cached. Mode and device
    are left to the caller. Loader errors propagate; Hugging Face HTTP errors
    carry the reachability note.
    """
    from huggingface_hub.errors import HfHubHTTPError

    try:
        return _load_reference(reference)
    except HfHubHTTPError as exc:
        _note_unreachable(exc, reference.location, reference.kind)
        raise


def _load_checkpoint_descriptor(descriptor: Mapping[str, Any]) -> BaseModel:
    """Build a new model from an inline ``conf/checkpoint/`` loader descriptor.

    Errors propagate as for :func:`_load_checkpoint_reference`, including the note.
    """
    from huggingface_hub.errors import HfHubHTTPError

    try:
        return _instantiate_loader(descriptor)
    except HfHubHTTPError as exc:
        _note_unreachable(exc, str(descriptor.get("path", descriptor["_target_"])), "mapping")
        raise


def _instantiate_loader(descriptor: Mapping[str, Any]) -> BaseModel:
    """Instantiate a loader descriptor, re-raising the loader's own error rather than Hydra's wrapper."""
    import hydra.utils
    from hydra.errors import InstantiationException

    try:
        return cast(BaseModel, hydra.utils.instantiate(descriptor, _convert_="all"))
    except InstantiationException as exc:
        if exc.__cause__ is None:
            raise
        raise exc.__cause__ from None


def _load_reference(reference: _CheckpointReference) -> BaseModel:
    if reference.kind == "zoo":
        alias = _load_bundled_registry()[reference.location]
        return _load_checkpoint_alias(
            alias, reference.location, cache=DEFAULT_CACHE_DIR, device=None, s3_kwargs=None, hf_token=None
        )
    if reference.kind == "config":
        from regrex._config import _compose_config

        cfg = _compose_config(
            overrides=[f"+{_CHECKPOINT_GROUP}={reference.location}"], context=reference.config_context
        )
        return _instantiate_loader(cfg[_CHECKPOINT_GROUP])
    if reference.kind in ("s3", "huggingface"):
        return _load_checkpoint_source(reference.location)
    return _load_local_checkpoint(Path(reference.location))
