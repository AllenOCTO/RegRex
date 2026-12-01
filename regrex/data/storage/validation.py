"""Dataset validation certificates and run-scoped distributed verification.

Certificates are trusted local artifacts, not signatures or protection against a
malicious writer. Local file identities detect ordinary out-of-band mutations without
reading DNA. Remote stores without immutable-version support are never certified.
All readers still require exclusive access with respect to writers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Generator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import zarr
from zarr.storage import LocalStore

from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from regrex.data.storage.validation_session import ValidationSession

logger = setup_logger(__name__)
VALIDATION_ATTR = "regrex_validation_version"
VALIDATOR_VERSION = 1


def invalidate_validation(root: zarr.Group) -> None:
    """Revoke a finalized version before a supported write, including failed writes.

    No marker is added to legacy stores. A fresh handle avoids restoring cached root
    attributes. External certificates are invalidated by the changed file fingerprint.
    """
    from regrex.data.storage.dataset_store import store_path_of

    fresh = zarr.open_group(store_path_of(root), mode="a")
    if VALIDATION_ATTR in fresh.attrs:
        fresh.attrs[VALIDATION_ATTR] = {"id": uuid4().hex, "state": "mutable"}


def _file_fingerprint(root: zarr.Group) -> dict[str, str] | None:
    """Fingerprint local file state, not contents; unsupported backends fail closed.

    Returns two digests from one walk. `identity` covers each file's inode, size, mtime and
    ctime, and keys certificates and run receipts: ctime also changes when a write restores
    the previous mtime. `contents` leaves ctime out, for detecting writers between two reads:
    some filesystems, such as Lustre, update ctime seconds after a write completes, with
    nothing else changing.
    """
    if not isinstance(root.store, LocalStore):
        return None
    path = Path(root.store.root)
    if path.is_symlink():
        return None
    identity = hashlib.sha256()
    contents = hashlib.sha256()

    def failed(error: OSError) -> None:
        logger.error("Cannot fingerprint dataset %s: %s", path, error)
        raise error

    for directory, dirs, files in os.walk(path, onerror=failed):
        for name in sorted([*dirs, *files]):
            item = Path(directory) / name
            if item.is_symlink():
                return None
        dirs.sort()
        for name in sorted(files):
            item = Path(directory) / name
            stat = item.stat()
            record = (item.relative_to(path).as_posix(), stat.st_ino, stat.st_size, stat.st_mtime_ns)
            contents.update(json.dumps(record, separators=(",", ":")).encode())
            identity.update(json.dumps((*record, stat.st_ctime_ns), separators=(",", ":")).encode())
    return {"identity": identity.hexdigest(), "contents": contents.hexdigest()}


def _state(session: ValidationSession) -> dict[str, Any]:
    from regrex.data.storage.dataset_store import open_store, read_inventory

    root = open_store(session.store_path)
    state = {
        "validator": VALIDATOR_VERSION,
        "source": str(Path(session.store_path).absolute())
        if isinstance(root.store, LocalStore)
        else session.store_path,
        "species": list(session._species),
        "version": root.attrs.get(VALIDATION_ATTR),
        "inventory": read_inventory(root).to_dict(),
        "metadata": session._snapshot(root),
        "files": _file_fingerprint(root),
    }
    return json.loads(json.dumps(state))


def _same_contents(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """Whether two states describe the same dataset, ignoring ctime-only file changes."""

    def contents(state: dict[str, Any]) -> dict[str, Any]:
        files = state["files"]
        return {**state, "files": None if files is None else files["contents"]}

    return contents(first) == contents(second)


def _certificate_path(store_path: str, explicit: str | Path | None) -> Path | None:
    if explicit is not None:
        return Path(explicit)
    if "://" in store_path:
        return None
    return Path(store_path).with_name(Path(store_path).name + ".validation.json")


def _read_certificate(path: Path | None, state: dict[str, Any]) -> dict[str, Any] | None:
    if path is None or state["files"] is None:
        return None
    try:
        certificate = json.loads(path.read_text())
        saved = certificate["state"]
        # A certificate may cover more species than this run, never fewer.
        species = state["species"]
        if not set(species).issubset(saved["species"]):
            return None
        saved = {**saved, "species": species, "metadata": {name: saved["metadata"][name] for name in species}}
        if certificate["format"] == VALIDATOR_VERSION and isinstance(certificate["id"], str) and saved == state:
            return {"state": state, "source": "certificate"}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Cannot reuse validation certificate %s; verifying afresh: %s", path, exc)
    return None


def reuse_certificate(session: ValidationSession, *, certificate_path: str | Path | None = None) -> bool:
    """Accept a current certificate for metadata discovery, without a fallback DNA scan."""
    path = _certificate_path(session.store_path, certificate_path)
    # Fingerprinting walks every store file; skip it when there is no certificate to compare.
    if path is None or not path.is_file():
        return False
    if _read_certificate(path, _state(session)) is None:
        return False
    session.assert_current()
    session._integrity_verified = True
    session.validation_source = "certificate"
    return True


@contextmanager
def validation_group(timeout: float) -> Generator[ProcessGroup | None]:
    """Keep a bounded control group alive through dataset publication."""
    import torch.distributed as dist

    if not math.isfinite(timeout) or timeout <= 0:
        message = "validation_timeout must be a finite positive number of seconds."
        logger.error(message)
        raise ValueError(message)
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    group = dist.new_group(backend="gloo", timeout=timedelta(seconds=timeout)) if distributed else None
    try:
        yield group
    finally:
        if group is not None:
            dist.destroy_process_group(group)


@contextmanager
def validation_errors(group: ProcessGroup | None) -> Generator[None]:
    """Exchange rank-local failures before any rank proceeds to the next phase."""
    import torch.distributed as dist

    error = None
    try:
        yield
    except Exception as exc:
        logger.error("Dataset validation failed: %s", exc)
        if group is None:
            raise
        error = f"{type(exc).__name__}: {exc}"
    if group is not None:
        errors: list[str | None] = [None] * dist.get_world_size(group)
        dist.all_gather_object(errors, error, group=group)
        for rank, failure in enumerate(errors):
            if failure is not None:
                message = f"Dataset validation failed on rank {rank}: {failure}"
                logger.error(message)
                raise ValueError(message)


def finalize_dataset(
    store_path: str | Path, *, certificate_path: str | Path | None = None, read_only: bool = False
) -> Path:
    """Fully verify a local dataset and atomically publish its version certificate.

    Use `read_only=True` with an external certificate path to leave the store
    untouched. Finalize only with no concurrent readers or writers. Certificates bind
    to this filesystem instance; copying a store requires re-finalization. No target
    value checks beyond the existing structural contract are claimed.
    """
    from regrex.data.storage.dataset import open_dataset
    from regrex.data.storage.dataset_store import open_store
    from regrex.data.storage.validation_session import ValidationSession

    dataset = open_dataset(store_path)
    root = open_store(dataset.store_path)
    if _file_fingerprint(root) is None:
        message = "Certificates require a local store without symlinks; other stores verify at each setup."
        logger.error(message)
        raise ValueError(message)
    output = _certificate_path(dataset.store_path, certificate_path)
    assert output is not None
    source = Path(dataset.store_path).resolve()
    if output.resolve().is_relative_to(source):
        message = "Write the certificate outside the dataset store."
        logger.error(message)
        raise ValueError(message)
    if read_only and certificate_path is None:
        message = "Read-only finalization requires an explicit external certificate_path."
        logger.error(message)
        raise ValueError(message)
    version = uuid4().hex
    if not read_only:
        writer = zarr.open_group(dataset.store_path, mode="a")
        writer.attrs[VALIDATION_ATTR] = {"id": version, "state": "finalized"}
    session = None
    try:
        session = ValidationSession(dataset.store_path, dataset.species_names)
        before = _state(session)
        for species in dataset.species_names:
            # A certificate must cover DNA, not just the optional tracks-only contract.
            session.resolve(species, "sequences")
            session.resolve(species, "tracks")
        session.finish()
        after = _state(session)
        if not _same_contents(after, before):
            message = "Dataset changed during finalization; retry without writers."
            logger.error(message)
            raise ValueError(message)
        payload = {"format": VALIDATOR_VERSION, "id": version, "state": after}
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + f".{uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    except Exception as exc:
        logger.error("Dataset finalization failed for %s: %s", store_path, exc)
        if not read_only:
            invalidate_validation(root)
        raise
    finally:
        if session is not None:
            session.close()
    return output


def prepare_validation(
    session: ValidationSession,
    *,
    certificate_path: str | Path | None = None,
    receipt: dict[str, Any] | None = None,
    group: ProcessGroup | None = None,
) -> dict[str, Any]:
    """Coordinate a fresh check or reuse a current certificate/run receipt.

    Must be called by every rank within `validation_group()`.
    Receipts are held only by a datamodule inside an explicitly started run.
    Without a filesystem fingerprint, each rank must verify its own store.
    """
    import torch.distributed as dist

    with validation_errors(group):
        state = _state(session)
    if group is not None:
        states: list[Any] = [None] * dist.get_world_size(group)
        dist.all_gather_object(states, state, group=group)
        if not all(_same_contents(other, state) for other in states):
            message = "Distributed ranks see different dataset versions or species; aborting validation."
            logger.error(message)
            raise ValueError(message)
    validate_here = group is None or state["files"] is None or dist.get_rank() == 0
    result: list[Any] = [None]
    with validation_errors(group):
        if validate_here:
            accepted = (
                receipt
                if state["files"] is not None and receipt is not None and receipt.get("state") == state
                else None
            )
            if accepted is not None:
                accepted = {"state": state, "source": "run"}
            else:
                accepted = _read_certificate(_certificate_path(session.store_path, certificate_path), state)
            if accepted is not None:
                session._integrity_verified = True
            for entry in session.inventory.entries:
                if entry.species in session._species:
                    session.resolve(entry.species, entry.axis)
            after = _state(session)
            if not _same_contents(after, state):
                raise ValueError("Dataset changed during validation; retry without writers.")
            result[0] = {"state": after, "source": accepted["source"] if accepted else "fresh"}
    if group is not None:
        dist.broadcast_object_list(result, src=0, group=group)
    proof = result[0]
    # Single-process validation just compared the state with nothing in between; only ranks
    # receiving a broadcast proof need a fresh comparison.
    if group is not None:
        with validation_errors(group):
            if not _same_contents(proof["state"], _state(session)):
                raise ValueError("Dataset changed before validation results were consumed.")
    session._integrity_verified = True
    session.validation_source = proof["source"] if validate_here else "distributed"
    return proof
