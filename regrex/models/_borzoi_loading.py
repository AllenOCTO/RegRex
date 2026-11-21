"""Verified loading of pretrained Borzoi artifacts.

``borzoi_pytorch.Borzoi.from_pretrained`` is the transformers ``PreTrainedModel`` loader:
a tensor the artifact lacks is reported in a warning and left randomly initialized, and
nothing is compared after loading. RegRex also keeps Borzoi's heads at
``_heads.<species>.*`` (see :mod:`regrex.models.borzoi`), while the published ``johahi``
checkpoints store them as upstream's ``human_head.*`` / ``mouse_head.*``.

:func:`load_verified_borzoi` replaces it for pretrained use:

1. resolve the artifact (a Hub repo at a revision, or a local directory) to
   ``config.json`` + ``model.safetensors`` and record its identity;
2. translate the legacy head names with an exact table (:data:`LEGACY_HEAD_PREFIXES`);
3. build the module (:func:`build_module`) with exactly the heads the artifact holds, load every parameter and
   persistent buffer strictly, and compare each live tensor with the saved one. The only
   non-persistent buffers (each attention layer's relative ``positions``) are not part of
   the checkpoint; the module derives them from the config.

Any discrepancy raises; nothing is skipped or initialized silently. The returned record is
what :attr:`regrex.models.base.BaseModel.pretrained_load` holds.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from borzoi_pytorch import Borzoi
from borzoi_pytorch.config_borzoi import BorzoiConfig

from regrex.models._model_state import tensor_digest
from regrex.models.borzoi import BORZOI_HEAD_IN_CHANNELS, _attach_heads
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
#: Head prefixes of the published ``johahi/borzoi-replicate-*`` checkpoints, mapped to
#: RegRex's ``_heads.<species>.`` names. Only these legacy names are translated.
LEGACY_HEAD_PREFIXES: Mapping[str, str] = {"human_head.": "_heads.human.", "mouse_head.": "_heads.mouse."}
NATIVE_HEAD_PREFIX = "_heads."
HEAD_PARAMETERS = ("weight", "bias")
HEAD_IN_CHANNELS = BORZOI_HEAD_IN_CHANNELS  # every head is Conv1d(1920, tracks, 1)
AUDIT_VERIFIED = "verified"


@dataclass(frozen=True)
class ResolvedArtifact:
    """Where a pretrained artifact's files are and what identifies them."""

    directory: Path
    identity: dict[str, Any]


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_artifact(model_name: str, *, revision: str | None, token: str | None) -> ResolvedArtifact:
    """Resolve *model_name* to a directory holding ``config.json`` and ``model.safetensors``.

    An existing local directory is used as is (``revision`` must be ``None``); any other name
    is a Hugging Face Hub repo id, downloaded (or read from the local Hub cache) at
    ``revision``. The identity records the resolved Hub commit, which is the cache snapshot's
    directory name, so a cached or offline load keeps the commit it actually read. The token
    is used for the download only and never recorded.

    Raises:
        ValueError: ``revision`` given for a local directory.
        FileNotFoundError: The directory lacks ``config.json`` or ``model.safetensors``.
    """
    local = Path(model_name).expanduser()
    if local.is_dir():
        if revision is not None:
            msg = f"revision={revision!r} applies to a Hub repo; {model_name!r} is a local directory."
            logger.error(msg)
            raise ValueError(msg)
        directory = local.resolve()
        identity: dict[str, Any] = {"source": "local", "path": str(directory)}
    else:
        from huggingface_hub import snapshot_download

        directory = Path(
            snapshot_download(model_name, revision=revision, token=token, allow_patterns=[CONFIG_FILE, WEIGHTS_FILE])
        )
        identity = {
            "source": "huggingface",
            "repo_id": model_name,
            "requested_revision": revision,
            "resolved_revision": directory.name,
        }
    for name in (CONFIG_FILE, WEIGHTS_FILE):
        if not (directory / name).is_file():
            msg = (
                f"Pretrained Borzoi artifact {model_name!r} has no {name} (looked in {directory}); "
                f"verified loading needs {CONFIG_FILE} and {WEIGHTS_FILE}."
            )
            logger.error(msg)
            raise FileNotFoundError(msg)
    identity["weights_file"] = WEIGHTS_FILE
    identity["weights_sha256"] = _sha256(directory / WEIGHTS_FILE)
    identity["config_sha256"] = _sha256(directory / CONFIG_FILE)
    return ResolvedArtifact(directory=directory, identity=identity)


def dependency_identity() -> dict[str, Any]:
    """Return the installed ``borzoi-pytorch`` distribution's version and VCS commit, when recorded."""
    dist = metadata.distribution("borzoi-pytorch")
    record: dict[str, Any] = {"package": "borzoi-pytorch", "version": dist.version, "url": None, "commit": None}
    direct_url = dist.read_text("direct_url.json")
    if direct_url:
        parsed = json.loads(direct_url)
        record["url"] = parsed.get("url")
        record["commit"] = parsed.get("vcs_info", {}).get("commit_id")
    return record


def translate_state_dict(saved: Mapping[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Rename legacy head keys to RegRex's ``_heads.<species>.`` names; return the state and the renames.

    ``human_head.weight`` becomes ``_heads.human.weight`` (see :data:`LEGACY_HEAD_PREFIXES`);
    every other key is kept unchanged, so unknown keys still fail the strict load.

    Raises:
        ValueError: A legacy and a native key name the same tensor.
    """
    translated: dict[str, torch.Tensor] = {}
    source: dict[str, str] = {}  # translated key -> the saved key it came from
    for key, tensor in saved.items():
        target = next(
            (native + key[len(legacy) :] for legacy, native in LEGACY_HEAD_PREFIXES.items() if key.startswith(legacy)),
            key,
        )
        if target in source:
            msg = (
                f"Pretrained Borzoi checkpoint holds both {source[target]!r} and {key!r} for {target!r}; "
                "legacy and native head names must not both be present."
            )
            logger.error(msg)
            raise ValueError(msg)
        source[target] = key
        translated[target] = tensor
    renames = {key: target for target, key in source.items() if key != target}
    return translated, renames


def saved_heads(state: Mapping[str, torch.Tensor]) -> dict[str, int]:
    """Return ``{species: tracks}`` for the complete heads in a translated state dict.

    Raises:
        ValueError: A head lacks its weight or bias, holds another parameter, or has a shape
            other than ``(tracks, 1920, 1)`` / ``(tracks,)``.
    """
    parameters: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in state.items():
        if key.startswith(NATIVE_HEAD_PREFIX):
            species, _, name = key[len(NATIVE_HEAD_PREFIX) :].partition(".")
            parameters.setdefault(species, {})[name] = tensor
    heads: dict[str, int] = {}
    for species, found in sorted(parameters.items()):
        if set(found) != set(HEAD_PARAMETERS):
            msg = (
                f"Pretrained Borzoi head {species!r} must hold exactly {list(HEAD_PARAMETERS)}, found {sorted(found)}."
            )
            logger.error(msg)
            raise ValueError(msg)
        weight, bias = found["weight"], found["bias"]
        tracks = int(weight.shape[0]) if weight.dim() == 3 else -1
        if tracks < 1 or tuple(weight.shape) != (tracks, HEAD_IN_CHANNELS, 1) or tuple(bias.shape) != (tracks,):
            msg = (
                f"Pretrained Borzoi head {species!r} has weight {tuple(weight.shape)} and bias {tuple(bias.shape)}; "
                f"expected (tracks, {HEAD_IN_CHANNELS}, 1) and (tracks,) with tracks >= 1."
            )
            logger.error(msg)
            raise ValueError(msg)
        heads[species] = tracks
    if not heads:
        msg = "Pretrained Borzoi checkpoint holds no prediction head (no human_head.*, mouse_head.* or _heads.*)."
        logger.error(msg)
        raise ValueError(msg)
    return heads


def _check_declared_heads(raw_config: Mapping[str, Any], heads: Mapping[str, int], where: Path) -> None:
    """Reject a config that declares heads the saved tensors do not hold, or the reverse."""
    declared = raw_config.get("output_heads")
    if declared is not None and dict(declared) != dict(heads):
        msg = f"{where}: config output_heads {dict(declared)} do not match the saved heads {dict(heads)}."
        logger.error(msg)
        raise ValueError(msg)
    for species in ("human", "mouse"):
        flag = raw_config.get(f"enable_{species}_head")
        if flag is not None and bool(flag) != (species in heads):
            msg = (
                f"{where}: config enable_{species}_head={flag} but the saved heads are {sorted(heads)}; "
                "the artifact's config and tensors disagree."
            )
            logger.error(msg)
            raise ValueError(msg)


def build_module(config: BorzoiConfig, heads: Mapping[str, int]) -> Borzoi:
    """Build upstream Borzoi from *config* without its fixed heads, with RegRex's named *heads* attached.

    The module is built on the CPU in float32 whatever the caller's default device or
    dtype (``torch.set_default_dtype``, ``torch.set_default_device``), so the comparison with
    the saved CPU tensors does not depend on global PyTorch state; the globals are not changed.
    """
    config.enable_human_head = False
    config.enable_mouse_head = False
    with torch.device("cpu"):
        module = Borzoi(config)
        _attach_heads(
            module,
            {species: nn.Conv1d(HEAD_IN_CHANNELS, tracks, kernel_size=1) for species, tracks in heads.items()},
        )
    return module.to(dtype=torch.float32)


def qualified_class_name(module: nn.Module) -> str:
    """Return ``<module>.<qualname>`` of *module*'s exact class, e.g. ``torch.nn.modules.conv.Conv1d``."""
    cls = type(module)
    return f"{cls.__module__}.{cls.__qualname__}"


def combined_digest(state: Mapping[str, torch.Tensor], keys: list[str]) -> str:
    """Return one SHA-256 over ``keys`` of *state*: each key with its :func:`tensor_digest`, sorted."""
    combined = hashlib.sha256()
    for key in sorted(keys):
        combined.update(key.encode("utf-8"))
        combined.update(tensor_digest(state[key]).encode("ascii"))
    return combined.hexdigest()


def load_verified_borzoi(
    model_name: str, *, revision: str | None = None, token: str | None = None
) -> tuple[Borzoi, dict[str, Any]]:
    """Load a pretrained Borzoi with every saved tensor placed and checked; return it and its audit.

    The module is built on the CPU in float32 with exactly the heads the artifact holds (no
    spare randomly initialized head), so a human-only artifact yields a human-only module; a
    saved tensor of another dtype is rejected, not cast. After a strict load every live
    parameter and persistent buffer is compared with the saved tensor by ``torch.equal``
    before any device move or cast.

    Returns:
        The module in eval mode and the load record: ``artifact`` identity, ``dependency``
        identity, ``trunk`` (``{"tensors": count, "digest", "excludes"}``: :func:`combined_digest`
        of every tensor whose key does not start with ``excludes``, the head namespace), ``heads`` (``{species: {"tracks", "module", "class", "tensors": {key: digest}}}``),
        ``renamed_keys``, ``verified_tensors`` and ``audit`` (``"verified"``). Keys are
        relative to the wrapper (``model.<state key>``).

    Raises:
        ValueError: Ambiguous or malformed heads, config/tensor disagreement, missing or
            unexpected keys, or shape/dtype mismatches.
        FileNotFoundError: The artifact lacks its config or safetensors weights.
    """
    from safetensors.torch import load_file

    artifact = resolve_artifact(model_name, revision=revision, token=token)
    config_path = artifact.directory / CONFIG_FILE
    # One snapshot of the config: its bytes are checked against the recorded hash and are
    # the only source of the architecture built below, so the record names what is loaded.
    config_bytes = config_path.read_bytes()
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    if config_sha256 != artifact.identity["config_sha256"]:
        msg = (
            f"Pretrained Borzoi {model_name!r}: {CONFIG_FILE} changed while it was loaded "
            f"(sha256 {artifact.identity['config_sha256']} recorded, {config_sha256} read); load it again."
        )
        logger.error(msg)
        raise ValueError(msg)
    raw_config = json.loads(config_bytes)
    saved, renames = translate_state_dict(load_file(str(artifact.directory / WEIGHTS_FILE), device="cpu"))
    heads = saved_heads(saved)
    _check_declared_heads(raw_config, heads, config_path)

    model = build_module(BorzoiConfig.from_dict(raw_config), heads)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(saved))
    unexpected = sorted(set(saved) - set(expected))
    mismatched = sorted(
        f"{key}: saved {tuple(saved[key].shape)} {saved[key].dtype}, module {tuple(value.shape)} {value.dtype}"
        for key, value in expected.items()
        if key in saved and (saved[key].shape != value.shape or saved[key].dtype != value.dtype)
    )
    if missing or unexpected or mismatched:
        msg = (
            f"Pretrained Borzoi {model_name!r} does not match the Borzoi module RegRex builds: "
            f"missing {missing}, unexpected {unexpected}, mismatched {mismatched}."
        )
        logger.error(msg)
        raise ValueError(msg)
    model.load_state_dict(saved, strict=True)
    live = model.state_dict()
    differing = sorted(key for key, tensor in saved.items() if not torch.equal(live[key], tensor))
    if differing:
        msg = f"Pretrained Borzoi {model_name!r}: live tensors differ from the saved ones after loading: {differing}."
        logger.error(msg)
        raise ValueError(msg)
    # The file was hashed before load_file read it again; a file replaced in between would
    # make the recorded hash describe other tensors than the ones just verified.
    loaded_sha256 = _sha256(artifact.directory / WEIGHTS_FILE)
    if loaded_sha256 != artifact.identity["weights_sha256"]:
        msg = (
            f"Pretrained Borzoi {model_name!r}: {WEIGHTS_FILE} changed while it was loaded "
            f"(sha256 {artifact.identity['weights_sha256']} before, {loaded_sha256} after); load it again."
        )
        logger.error(msg)
        raise ValueError(msg)
    model.eval()

    trunk = {f"model.{key}": tensor for key, tensor in saved.items() if not key.startswith(NATIVE_HEAD_PREFIX)}
    record = {
        "loader": "regrex.models.borzoi.BorzoiWrapper.from_pretrained",
        "artifact": artifact.identity,
        "dependency": dependency_identity(),
        "trunk": {
            "tensors": len(trunk),
            "digest": combined_digest(trunk, list(trunk)),
            "excludes": f"model.{NATIVE_HEAD_PREFIX}",  # every key under it is a head's, however built
        },
        "heads": {
            species: {
                "tracks": tracks,
                # The head's module path and exact class: a replacement keeping these tensors
                # (a subclass, extra parameters) is not the artifact's head.
                "module": f"model.{NATIVE_HEAD_PREFIX}{species}",
                "class": qualified_class_name(model._heads[species]),
                "tensors": {
                    f"model.{NATIVE_HEAD_PREFIX}{species}.{name}": tensor_digest(
                        saved[f"{NATIVE_HEAD_PREFIX}{species}.{name}"]
                    )
                    for name in HEAD_PARAMETERS
                },
            }
            for species, tracks in heads.items()
        },
        "renamed_keys": dict(sorted(renames.items())),
        "verified_tensors": len(saved),
        "audit": AUDIT_VERIFIED,
    }
    logger.info(
        "Verified pretrained Borzoi %s: %d tensors, heads %s",
        model_name,
        len(saved),
        dict(heads),
    )
    return model, record
