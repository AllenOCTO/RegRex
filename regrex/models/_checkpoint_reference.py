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
propagate; no other source is tried.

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

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from regrex.models.base import BaseModel
from regrex.models.checkpoint_utils import DEFAULT_CACHE_DIR, _load_checkpoint_source, load_lightning_checkpoint
from regrex.models.model_zoo import (
    _CHECKPOINT_GROUP,
    _call_checkpoint_loader,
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
    from regrex._config import _group_options

    if checkpoint_source not in get_args(CheckpointSource):
        msg = f"Unknown checkpoint_source {checkpoint_source!r}. Expected one of {list(get_args(CheckpointSource))}."
        logger.error(msg)
        raise ValueError(msg)
    if checkpoint_source != "auto":
        return _resolve_explicit_source(
            reference, checkpoint_source, config_context=config_context, registry=registry, hf_token=hf_token
        )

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
        _probe_hf_repo(reference, hf_token)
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
        f"  - local path: no file at {local_path}\n"
        f"Pass checkpoint_source= (one of {list(get_args(_SourceKind))}) to choose a source explicitly."
    )
    logger.error(msg)
    raise FileNotFoundError(msg)


def _resolve_explicit_source(
    reference: str,
    source: _SourceKind,
    *,
    config_context: "_ConfigContext | None",
    registry: Mapping[str, dict] | None,
    hf_token: str | None,
) -> _CheckpointReference:
    """Resolve *reference* as *source* only; no other source is tried."""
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
            _probe_hf_repo(reference, hf_token)
            return _CheckpointReference("huggingface", reference)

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
        logger.error(
            "Hugging Face probe for checkpoint %r failed (%s: %s); no other source is tried. "
            "For a local file, pass checkpoint_source='local' or spell it './%s'.",
            repo_id,
            type(exc).__name__,
            exc,
            repo_id,
        )
        raise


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

    Every call constructs a fresh module; no model is cached. *device* maps
    checkpoint weights when loading; the final mode and placement are left to
    the caller. Pass the *registry* the reference was resolved with. Loader
    errors propagate.
    """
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
        return _call_checkpoint_loader(
            cfg[_CHECKPOINT_GROUP], cache=cache, device=device, s3_kwargs=s3_kwargs, hf_token=hf_token
        )
    if reference.kind in ("s3", "huggingface"):
        return _load_checkpoint_source(
            reference.location, device=device, cache_dir=cache, s3_kwargs=s3_kwargs, hf_token=hf_token
        )
    return load_lightning_checkpoint(Path(reference.location), device=device)
