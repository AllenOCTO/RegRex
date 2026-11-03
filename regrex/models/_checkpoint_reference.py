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

The order above is ``checkpoint_source="auto"``, the default. Any other
:data:`CheckpointSource` value selects that one source: the string must fit it
(for example an existing file for ``"local"``, an ``s3://`` URI for ``"s3"``),
or resolution fails without trying another source. ``"local"`` never contacts
the Hub, so ``best.ckpt`` resolves offline.

Once a source is selected, its composition, download and load errors
propagate; no other source is tried. A loader instantiated from a descriptor
raises its own exception, not Hydra's ``InstantiationException`` wrapper. A
Hugging Face probe failure, a Hub error from any loader, and a connectivity
``OSError`` from a loader that downloads its weights, keep their type and carry a note
(logged and attached with ``add_note``) naming the reference and source that could not
be reached, the likely causes and the local-path spelling. An ``OSError`` that carries
an ``errno`` is an operating-system failure (a full disk, an unwritable cache directory,
a missing file), not a reachability problem, and propagates unchanged from any loader;
so does every error from a descriptor whose loader reads a local file, such as
``load_lightning_checkpoint`` or AlphaGenome weights on disk.

Public :func:`~regrex.models.model_zoo.load_model` uses this same order. Its
settings reach both steps as optional keyword arguments: a caller *registry*
(a loaded ``registry_path`` file) replaces the bundled zoo names in step 1 and
must be passed to both steps; *hf_token* reaches the probe and the download;
*cache_dir*, *device* and *s3_kwargs* reach the loaders. Omitted, each keeps
its default: bundled zoo names, the ``HF_TOKEN`` environment token, the default
cache and no device mapping.

An optional :class:`~regrex._config._ConfigContext` adds captured external
config directories to the config lookup. A config reference keeps the context
it was found with, so loading composes from the same directories. The zoo index
stays bundled-only; without a context, lookup uses packaged configs as before.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

from regrex.models.base import BaseModel
from regrex.models.checkpoint_utils import DEFAULT_CACHE_DIR, _load_checkpoint_source, load_lightning_checkpoint
from regrex.models.model_zoo import (
    _CHECKPOINT_GROUP,
    _call_checkpoint_loader,
    _downloads_weights,
    _load_bundled_registry,
    _load_checkpoint_alias,
    _load_registered,
)
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex._config import _ConfigContext

logger = setup_logger(__name__)

_SourceKind = Literal["zoo", "config", "s3", "huggingface", "local"]
CheckpointSource = Literal["auto", _SourceKind]
"""How a checkpoint string is read: ``"auto"`` tries every source in order; any other value is the only source."""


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


def _check_checkpoint_source(checkpoint_source: object) -> CheckpointSource:
    """Return *checkpoint_source* if it is a :data:`CheckpointSource` value; raise ``ValueError`` otherwise."""
    if checkpoint_source not in get_args(CheckpointSource):
        msg = f"Unknown checkpoint_source {checkpoint_source!r}. Expected one of {list(get_args(CheckpointSource))}."
        logger.error(msg)
        raise ValueError(msg)
    return cast(CheckpointSource, checkpoint_source)


def _resolve_checkpoint_reference(
    reference: str,
    config_context: "_ConfigContext | None" = None,
    *,
    checkpoint_source: CheckpointSource = "auto",
    registry: Mapping[str, dict] | None = None,
    hf_token: str | None = None,
) -> _CheckpointReference:
    """Select the source for *reference* without loading, instantiating or downloading.

    See the module docstring for the source order, *checkpoint_source*, the
    Hugging Face ambiguity rule and the optional *registry* and *hf_token*. The
    optional Hugging Face metadata probe is this function's only network call.
    *config_context* only changes the ``checkpoint/`` config lookup.

    Raises
    ------
    FileNotFoundError
        If no source matches, or ``checkpoint_source="local"`` names no file; the
        ``"auto"`` message lists each source and why it missed.
    ValueError
        If *checkpoint_source* is unknown, or *reference* does not fit the
        explicit source it names.
    ValueError, FileNotFoundError
        If the bundled zoo index or a descriptor it selects is malformed or missing,
        whatever *reference* is (not read when *registry* is given).
    huggingface_hub.errors.HfHubHTTPError, OSError
        Any Hugging Face probe failure, unchanged (see the module docstring).
    """
    classified = _classify_checkpoint_reference(
        reference, config_context, checkpoint_source=checkpoint_source, registry=registry
    )
    if classified is not None:
        return classified
    _probe_hf_repo(reference, hf_token)
    return _CheckpointReference("huggingface", reference)


def _classify_checkpoint_reference(
    reference: str,
    config_context: "_ConfigContext | None" = None,
    *,
    checkpoint_source: CheckpointSource = "auto",
    registry: Mapping[str, dict] | None = None,
) -> _CheckpointReference | None:
    """Select the source for *reference* offline, or return ``None`` when only the Hugging Face probe decides.

    This is :func:`_resolve_checkpoint_reference` up to its probe: ``None`` means
    *reference* is a valid repo ID that resolution would probe, under ``"auto"`` or
    ``"huggingface"``. It never contacts the network and raises the same errors.
    """
    checkpoint_source = _check_checkpoint_source(checkpoint_source)
    if checkpoint_source != "auto":
        return _classify_explicit_source(reference, checkpoint_source, config_context=config_context, registry=registry)

    from regrex._config import _group_options

    if reference in (_load_bundled_registry() if registry is None else registry):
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
        return None

    local_path = Path(reference).expanduser().absolute()
    if local_path.is_file():
        return _CheckpointReference("local", str(local_path))

    msg = (
        f"No checkpoint source matches {reference!r}:\n"
        f"  - model zoo: not a zoo name\n"
        f"  - checkpoint config: not a {_CHECKPOINT_GROUP}/ config option\n"
        f"  - S3: no s3:// scheme\n"
        f"  - Hugging Face: {hf_reason}\n"
        f"  - local path: no file at {local_path}\n"
        f"Pass checkpoint_source= (one of {list(get_args(_SourceKind))}) to choose a source explicitly."
    )
    logger.error(msg)
    raise FileNotFoundError(msg)


def _classify_explicit_source(
    reference: str,
    source: _SourceKind,
    *,
    config_context: "_ConfigContext | None",
    registry: Mapping[str, dict] | None,
) -> _CheckpointReference | None:
    """Classify *reference* as *source* only; no other source is tried. ``None`` awaits the Hugging Face probe."""
    if source == "local":
        local_path = Path(reference).expanduser().absolute()
        if local_path.is_file():
            return _CheckpointReference("local", str(local_path))
        msg = f"checkpoint_source='local' but there is no file at {local_path} (from {reference!r})."
        logger.error(msg)
        raise FileNotFoundError(msg)

    if source == "zoo":
        names = _load_bundled_registry() if registry is None else registry
        if reference in names:
            return _CheckpointReference("zoo", reference)
        problem = f"not a model zoo name; zoo names: {sorted(names)}"
    elif source == "config":
        from regrex._config import _group_options

        if reference in _group_options(_CHECKPOINT_GROUP, config_context):
            return _CheckpointReference("config", reference, config_context)
        problem = f"not a {_CHECKPOINT_GROUP}/ config option"
    elif source == "s3":
        if reference.startswith("s3://"):
            return _CheckpointReference("s3", reference)
        problem = "not an s3:// URI"
    else:
        from huggingface_hub.errors import HFValidationError
        from huggingface_hub.utils import validate_repo_id

        try:
            validate_repo_id(reference)
        except HFValidationError as exc:
            problem = f"not a valid Hugging Face repo ID: {exc}"
        else:
            return None

    msg = f"checkpoint_source={source!r} but {reference!r} is {problem}."
    logger.error(msg)
    raise ValueError(msg)


def _probe_hf_repo(repo_id: str, hf_token: str | None = None) -> None:
    """Confirm that *repo_id* is a Hugging Face model repo; every failure propagates."""
    from huggingface_hub import model_info

    from regrex.hub.auth import get_hf_token

    try:
        model_info(repo_id, token=get_hf_token(hf_token))
    except Exception as exc:
        _note_unreachable(exc, repo_id, "huggingface")
        raise


def _note_unreachable(exc: BaseException, reference: str, source: str) -> None:
    """Log and attach reachability guidance to *exc* without changing its type.

    The local-file spelling is suggested only for a Hugging Face repo ID, the one
    source whose string could also name a file; a zoo name, config name, S3 URI or
    descriptor never does.
    """
    note = (
        f"Checkpoint {reference!r} could not be reached from source {source!r} "
        f"({type(exc).__name__}); no other source is tried. Likely causes: a wrong name, "
        "no access to a gated or private repo, or missing credentials (set HF_TOKEN or run "
        "`hf auth login`)."
    )
    if source == "huggingface":
        note += f" For a local file, pass checkpoint_source='local', spell it './{reference}' or give an absolute path."
    logger.error("%s Original error: %s", note, exc)
    exc.add_note(note)


def _load_checkpoint_reference(
    reference: _CheckpointReference,
    *,
    registry: Mapping[str, dict] | None = None,
    cache_dir: str | Path | None = None,
    device: str | None = None,
    s3_kwargs: dict | None = None,
    hf_token: str | None = None,
) -> BaseModel:
    """Build a new model from *reference* with the existing leaf loaders.

    Every call constructs a fresh module in eval mode, whichever loader built it;
    no model is cached. *device* maps checkpoint weights when loading; placement
    is left to the caller. Pass the *registry* the reference was resolved with. Loader
    errors propagate; an ``OSError`` that :func:`_looks_unreachable` from a loader
    that downloads its weights carries the reachability note. A zoo name, S3 URI or
    repo ID always downloads; a ``checkpoint/`` config downloads only when its
    descriptor selects such a loader.
    """
    try:
        loaded = _load_reference(
            reference, registry=registry, cache_dir=cache_dir, device=device, s3_kwargs=s3_kwargs, hf_token=hf_token
        )
    except OSError as exc:
        if _looks_unreachable(exc, downloads=reference.kind in _REMOTE_KINDS):
            _note_unreachable(exc, reference.location, reference.kind)
        raise
    return _in_eval_mode(loaded)


def _load_checkpoint_descriptor(descriptor: Mapping[str, Any]) -> BaseModel:
    """Build a new model in eval mode from an inline ``conf/checkpoint/`` loader descriptor.

    Errors propagate as for :func:`_load_checkpoint_reference`, including the note
    when the descriptor selects a loader that downloads its weights.
    """
    with _remote_descriptor_note(descriptor, str(descriptor.get("path", descriptor["_target_"])), "mapping"):
        loaded = _instantiate_loader(descriptor)
    return _in_eval_mode(loaded)


def _in_eval_mode(loaded: BaseModel) -> BaseModel:
    """Return *loaded* in eval mode.

    The Lightning loader already returns eval mode, but the native Enformer, Borzoi
    and AlphaGenome ``from_pretrained`` paths set it on the inner library model only,
    leaving the wrapper's own flag in training mode. Normalizing here gives every
    checkpoint reference the same mode; the model zoo's ``load_model`` then applies
    its ``mode`` argument on top.
    """
    if not isinstance(loaded, BaseModel):
        return loaded  # the callers report the type error themselves
    loaded.eval()
    return loaded


# Reference kinds whose loader always downloads its weights. A ``checkpoint/`` config
# or inline mapping downloads only when its own source selection says so; see
# :func:`_remote_descriptor_note`.
_REMOTE_KINDS = frozenset({"zoo", "s3", "huggingface"})


def _is_hub_error(exc: BaseException) -> bool:
    """Return whether *exc* unequivocally comes from a Hugging Face Hub request."""
    from huggingface_hub.errors import HfHubHTTPError, OfflineModeIsEnabled

    return isinstance(exc, (HfHubHTTPError, OfflineModeIsEnabled))


def _looks_unreachable(exc: OSError, *, downloads: bool) -> bool:
    """Return whether *exc* says a remote source could not be reached.

    A Hub error does, from any loader. Any other ``OSError`` does only when the loader
    *downloads* its weights and the error carries no ``errno``: connectivity errors from
    ``requests`` and ``transformers`` (which raises a plain ``OSError`` when the Hub
    cannot be reached) leave ``errno`` unset, while operating-system failures such as a
    full disk (``ENOSPC``), an unwritable cache directory (``EACCES``) or a missing file
    (``ENOENT``) set it. A downloading loader can fail on its own disk, and that failure
    must not be blamed on the network or on credentials.
    """
    if _is_hub_error(exc):
        return True
    return downloads and exc.errno is None


@contextmanager
def _remote_descriptor_note(descriptor: Mapping[str, Any], reference: str, source: str) -> Iterator[None]:
    """Attach the reachability note to an ``OSError`` raised while downloading a descriptor's weights.

    The note is attached when the error :func:`_looks_unreachable` given whether the
    descriptor's source selection downloads
    (:func:`~regrex.models.model_zoo._downloads_weights`). A descriptor whose loader
    reads a local file raises that loader's error unchanged: a missing file has no Hub
    to reach.
    """
    try:
        yield
    except OSError as exc:
        if _looks_unreachable(exc, downloads=_downloads_weights(descriptor)):
            _note_unreachable(exc, reference, source)
        raise


@contextmanager
def _loader_errors() -> Iterator[None]:
    """Re-raise a loader's own error rather than Hydra's ``InstantiationException`` wrapper."""
    from hydra.errors import InstantiationException

    try:
        yield
    except InstantiationException as exc:
        if exc.__cause__ is None:
            raise
        raise exc.__cause__ from None


def _instantiate_loader(descriptor: Mapping[str, Any]) -> BaseModel:
    """Instantiate a loader descriptor as written, with the loader's own errors."""
    import hydra.utils

    with _loader_errors():
        return cast(BaseModel, hydra.utils.instantiate(descriptor, _convert_="all"))


def _load_reference(
    reference: _CheckpointReference,
    *,
    registry: Mapping[str, dict] | None,
    cache_dir: str | Path | None,
    device: str | None,
    s3_kwargs: dict | None,
    hf_token: str | None,
) -> BaseModel:
    cache = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    if reference.kind == "zoo":
        if registry is not None:
            return _load_registered(
                registry[reference.location],
                reference.location,
                cache=cache,
                device=device,
                s3_kwargs=s3_kwargs,
                hf_token=hf_token,
            )
        alias = _load_bundled_registry()[reference.location]
        return _load_checkpoint_alias(
            alias, reference.location, cache=cache, device=device, s3_kwargs=s3_kwargs, hf_token=hf_token
        )
    if reference.kind == "config":
        from regrex._config import _compose_config

        cfg = _compose_config(
            overrides=[f"+{_CHECKPOINT_GROUP}={reference.location}"], context=reference.config_context
        )
        descriptor = cfg[_CHECKPOINT_GROUP]
        with _remote_descriptor_note(descriptor, reference.location, "config"), _loader_errors():
            return _call_checkpoint_loader(
                descriptor, cache=cache, device=device, s3_kwargs=s3_kwargs, hf_token=hf_token
            )
    if reference.kind in ("s3", "huggingface"):
        return _load_checkpoint_source(
            reference.location, device=device, cache_dir=cache, s3_kwargs=s3_kwargs, hf_token=hf_token
        )
    return load_lightning_checkpoint(Path(reference.location), device=device)
