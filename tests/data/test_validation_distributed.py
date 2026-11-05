"""Real two-rank validation, with bounded workers and no external services.

Every case runs on CPU ranks over Gloo; one case repeats the Lightning DDP fit on two CUDA
devices over NCCL and skips without them.
"""

import functools
import json
import multiprocessing
import os
import shutil
import threading
import time
import traceback
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import lightning as L
import numpy as np
import pytest
import torch
import torch.distributed as dist
import zarr
from omegaconf import OmegaConf

from regrex.data.storage import annotation_storage, annotations, dataset_store, sequence_integrity, validation
from regrex.data.storage.validation_session import ValidationSession
from regrex.utils.sequence_encoding import NUM_BASES
from tests.data.test_validation_session import _module, _store

# Every case launches fresh CPU ranks and imports the training stack in each process.
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not dist.is_available() or not dist.is_gloo_available(), reason="CPU Gloo distributed support is required"
    ),
]

_WORLD_SIZE = 2
_PROCESS_TIMEOUT = 90
_NCCL_PROCESS_TIMEOUT = 180  # spawned ranks import torch and Lightning from scratch, then initialize CUDA
_GROUP_TIMEOUT = 30
_VALIDATION_TIMEOUT = 1
_HASH_DELAY = 4
_SETUP_TIMEOUT_BOUND = 20


class _TrainingProbe(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))

    def training_step(self, batch, batch_idx):
        return (self.scale * batch["seq"].float().mean() - batch["target"].mean()).square()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def _rank_worker(rank, store, rendezvous, output, scenario, backend):
    """Importable spawn target; only setup errors count as validation outcomes."""
    result = {"rank": rank, "pid": os.getpid(), "scans": 0, "checks": 0, "schemas": 0}
    on_gpu = backend == "nccl"
    original_hash = sequence_integrity._iter_stored_sequence_hashes
    original_state = validation._state
    original_make = ValidationSession._snapshot
    original_load = annotation_storage._load_checked
    original_read = annotation_storage._read_annotation
    original_schema = annotations.validate

    def hashed(group, **kwargs):
        result["scans"] += 1
        if scenario == "timeout" and rank == 0:
            # Delay actual DNA hashing, not a mocked collective or synthetic error.
            started = time.monotonic()
            threading.Event().wait(_HASH_DELAY)
            result["hash_delay"] = time.monotonic() - started
        return original_hash(group, **kwargs)

    def state(session):
        if scenario == "state_error" and rank == 1:
            raise OSError("rank-local state failure")
        observed = original_state(session)
        if scenario == "rank_local":
            # Model the same mount path on separate hosts; files and validation stay real.
            observed["source"] = str(Path(store).absolute())
        if scenario == "version" and rank == 1:
            # Model a stale rank-local version view without racing a shared writer.
            # All other identity fields and every distributed operation remain real.
            observed["version"] = {"id": "other-version", "state": "finalized"}
        return observed

    def snapshot(session, root):
        if scenario == "session_error" and rank == 1:
            raise OSError("rank-local session failure")
        return original_make(session, root)

    def loaded(root, entry, **kwargs):
        result["checks"] += 1
        return original_load(root, entry, **kwargs)

    def read(*args, **kwargs):
        if scenario == "annotation_error" and rank == 1:
            raise OSError("rank-local annotation failure")
        return original_read(*args, **kwargs)

    def schema(*args, **kwargs):
        result["schemas"] += 1
        return original_schema(*args, **kwargs)

    try:
        torch.set_num_threads(1)
        if on_gpu:
            torch.cuda.set_device(rank)
            result["device"] = torch.cuda.get_device_name(rank)
        dist.init_process_group(
            backend=backend,
            init_method=Path(rendezvous).as_uri(),
            rank=rank,
            world_size=_WORLD_SIZE,
            timeout=timedelta(seconds=_GROUP_TIMEOUT),
        )
        result["backend"] = dist.get_backend()
        result["world_size"] = dist.get_world_size()
        species = ("mouse",) if scenario == "scope" and rank == 1 else ("human",)
        timeout = _VALIDATION_TIMEOUT if scenario == "timeout" else _GROUP_TIMEOUT
        with (
            patch.object(sequence_integrity, "_iter_stored_sequence_hashes", side_effect=hashed),
            patch.object(validation, "_state", side_effect=state),
            patch.object(ValidationSession, "_snapshot", snapshot),
            patch.object(annotation_storage, "_load_checked", side_effect=loaded),
            patch.object(annotation_storage, "_read_annotation", side_effect=read),
            patch.object(annotations, "validate", side_effect=schema),
        ):
            local_store = Path(store).with_name(f"rank-{rank}.zarr") if scenario == "rank_local" else store
            module = _module(local_store, species, validation_timeout=timeout)
            if scenario == "task_requirements":
                module.set_training_requirements(
                    OmegaConf.create(
                        {
                            "task": {
                                "requires": {
                                    "data": {"target_kind": ["continuous"]} if rank == 1 else {},
                                    "model": {},
                                    "augment": {},
                                }
                            }
                        }
                    )
                )
            result["scans_before_setup"] = result["scans"]
            # Synchronize outside the short-lived validation group so startup time
            # cannot consume the deliberately small timeout in the timeout case.
            dist.barrier()
            started = time.monotonic()
            try:
                if scenario == "lightning":
                    from lightning.fabric.plugins.environments import TorchElasticEnvironment
                    from lightning.pytorch.strategies import DDPStrategy

                    os.environ.update(
                        RANK=str(rank),
                        LOCAL_RANK=str(rank),
                        WORLD_SIZE=str(_WORLD_SIZE),
                        LOCAL_WORLD_SIZE=str(_WORLD_SIZE),
                        GROUP_RANK="0",
                        MASTER_ADDR="127.0.0.1",
                        MASTER_PORT="29500",
                    )
                    L.seed_everything(module.seed)
                    model = _TrainingProbe()
                    trainer = L.Trainer(
                        accelerator="gpu" if on_gpu else "cpu",
                        devices=_WORLD_SIZE,
                        strategy=DDPStrategy(cluster_environment=TorchElasticEnvironment()),
                        max_epochs=1,
                        limit_train_batches=1,
                        limit_val_batches=0,
                        num_sanity_val_steps=0,
                        logger=False,
                        enable_checkpointing=False,
                        enable_progress_bar=False,
                        enable_model_summary=False,
                    )
                    trainer.fit(model, datamodule=module)
                    result["steps"] = trainer.global_step
                    result["weight"] = model.scale.detach().item()
                else:
                    module.setup("fit")
            except Exception as exc:
                result["error"] = {"type": type(exc).__name__, "message": str(exc)}
            else:
                result["error"] = None
            result["elapsed"] = time.monotonic() - started
            result["datasets"] = {
                name: getattr(module, f"{name}_dataset") is not None for name in ("train", "val", "test")
            }
            report = module.validation_report
            result["report"] = (
                {
                    "completed": report.completed,
                    "source": report.validation_source,
                    "statuses": [[s.entry.species, s.entry.axis, s.state] for s in report.statuses],
                    "reused": [[entry.species, entry.axis] for entry in report.reused_annotations],
                }
                if report is not None
                else None
            )
            result["receipt"] = module._run_validation
            if result["error"] is None:
                result["splits"] = {
                    name: {
                        "indices": list(dataset.indices),
                        "seq": dataset[0]["seq"].tolist(),
                    }
                    for name, dataset in (("train", module.train_dataset), ("val", module.val_dataset))
                }
    except BaseException:
        result["worker_error"] = traceback.format_exc()
    finally:
        # No final barrier: a failed peer must never prevent worker cleanup.
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except BaseException:
            result["cleanup_error"] = traceback.format_exc()
        Path(output).write_text(json.dumps(result), encoding="utf-8")


@functools.cache
def _rank_context() -> multiprocessing.context.BaseContext:
    """Fork each rank from one server that has already imported this module.

    Each rank still starts as a fresh child process with no test state, but it skips the ~10 s
    of torch, Lightning and regrex imports a ``spawn`` start pays per rank. The server inherits
    the environment of the first ``_run_ranks`` call, which every call sets the same way.
    """
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload([__name__])
    return context


def _run_ranks(tmp_path, store, scenario, monkeypatch, backend="gloo"):
    """Use one wall-clock join deadline, then terminate/kill any stranded child.

    Gloo ranks fork from the cached server without GPUs. NCCL ranks are spawned instead, so
    they see the GPUs of this process rather than the environment the server started with.
    """
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    if backend == "nccl":
        context = multiprocessing.get_context("spawn")
        timeout = _NCCL_PROCESS_TIMEOUT
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        context = _rank_context()
        timeout = _PROCESS_TIMEOUT
    rendezvous = tmp_path / "rendezvous"
    outputs = [tmp_path / f"rank-{rank}.json" for rank in range(_WORLD_SIZE)]
    processes = []
    try:
        deadline = time.monotonic() + timeout
        for rank, output in enumerate(outputs):
            process = context.Process(
                target=_rank_worker,
                args=(rank, str(store), str(rendezvous), str(output), scenario, backend),
                name=f"validation-{scenario}-rank-{rank}",
            )
            process.start()
            processes.append(process)
        for process in processes:
            process.join(timeout=max(0, deadline - time.monotonic()))
        diagnostics = {path.name: path.read_text() for path in outputs if path.exists()}
        assert not any(p.is_alive() for p in processes), f"Workers exceeded {timeout}s: {diagnostics}"
        assert [p.exitcode for p in processes] == [0, 0], diagnostics
        assert all(path.exists() for path in outputs), diagnostics
        results = [json.loads(path.read_text()) for path in outputs]
        for rank, result in enumerate(results):
            assert "worker_error" not in result, result
            assert "cleanup_error" not in result, result
            assert result["rank"] == rank
            assert result["backend"] == backend
            assert result["world_size"] == _WORLD_SIZE
            assert result["scans_before_setup"] == 0, result
        assert len({result["pid"] for result in results} | {os.getpid()}) == 3
        return results
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=5)
        for process in processes:
            if process.is_alive():
                process.kill()
        for process in processes:
            process.join(timeout=5)
            if not process.is_alive():
                process.close()
        rendezvous.unlink(missing_ok=True)


def test_ranks_start_with_this_module_already_imported(tmp_path):
    """A failed forkserver preload is silent; it would only make every rank import from scratch."""
    report = tmp_path / "modules.json"
    # ``exec`` comes from builtins, so starting the child imports nothing from this module.
    code = f"import json, sys; json.dump({__name__!r} in sys.modules, open({str(report)!r}, 'w'))"
    process = _rank_context().Process(target=exec, args=(code,))
    process.start()
    process.join(timeout=_PROCESS_TIMEOUT)
    assert process.exitcode == 0
    assert json.loads(report.read_text()) is True


def _assert_failed_without_datasets(results):
    for result in results:
        assert result["error"] is not None, result
        assert result["datasets"] == {"train": False, "val": False, "test": False}, result
        assert result["report"] is None or not result["report"]["completed"], result
        assert result["receipt"] is None, result


@pytest.mark.parametrize("certified", [False, True])
def test_fit_reuses_full_integrity_across_two_ranks(tmp_path, monkeypatch, certified):
    store = _store(tmp_path / "data.zarr")
    assert validation.VALIDATION_ATTR not in zarr.open_group(store, mode="r").attrs
    assert not store.with_name(store.name + ".validation.json").exists()
    if certified:
        validation.finalize_dataset(store)
    results = _run_ranks(tmp_path, store, "success", monkeypatch)

    assert [result["scans"] for result in results] == ([0, 0] if certified else [1, 0]), results
    assert [result["checks"] for result in results] == ([0, 0] if certified else [2, 0]), results
    assert [result["schemas"] for result in results] == ([0, 0] if certified else [2, 0]), results
    for rank, result in enumerate(results):
        assert result["error"] is None, result
        assert result["datasets"] == {"train": True, "val": True, "test": False}
        assert result["report"]["completed"]
        reused = certified or rank != 0
        assert sorted(result["report"]["statuses"]) == (
            []
            if reused
            else [
                ["human", "sequences", "ok"],
                ["human", "tracks", "ok"],
            ]
        )
        assert sorted(result["report"]["reused"]) == ([["human", "sequences"], ["human", "tracks"]] if reused else [])
        assert result["splits"]["train"]["indices"] == [0, 1]
        assert result["splits"]["val"]["indices"] == [2]
    source = "certificate" if certified else "fresh"
    assert [result["report"]["source"] for result in results] == [source, "distributed"]
    assert results[0]["receipt"] == results[1]["receipt"]
    assert results[0]["receipt"]["source"] == source
    assert results[0]["splits"] == results[1]["splits"]


@pytest.mark.parametrize("corrupt_follower", [False, True])
def test_unfingerprintable_rank_local_stores_are_each_verified(tmp_path, monkeypatch, corrupt_follower):
    store = _store(tmp_path / "data.zarr")
    follower = tmp_path / "follower.zarr"
    shutil.copytree(store, follower)
    if corrupt_follower:
        seq = zarr.open_group(follower, mode="a")["human/seq"]
        seq[0] = (np.asarray(seq[0]) + 1) % NUM_BASES
    for rank, target in enumerate((store, follower)):
        link = tmp_path / f"rank-{rank}.zarr"
        link.symlink_to(target, target_is_directory=True)
        assert validation._file_fingerprint(dataset_store.open_store(link)) is None
    results = _run_ranks(tmp_path, store, "rank_local", monkeypatch)

    assert [result["scans"] for result in results] == [1, 1], results
    if corrupt_follower:
        _assert_failed_without_datasets(results)
        assert results[0]["error"] == results[1]["error"]
        assert "Dataset validation failed on rank 1" in results[0]["error"]["message"]
        assert "does not match stored seq" in results[0]["error"]["message"]
    else:
        assert [result["checks"] for result in results] == [2, 2], results
        for result in results:
            assert result["error"] is None, result
            assert result["report"]["completed"]
            assert result["report"]["source"] == "fresh"
            assert sorted(result["report"]["statuses"]) == [
                ["human", "sequences", "ok"],
                ["human", "tracks", "ok"],
            ]
            assert result["report"]["reused"] == []
            assert result["receipt"]["state"]["files"] is None
        assert results[0]["splits"] == results[1]["splits"]


def test_rank_zero_dna_mismatch_fails_both_ranks_without_partial_datasets(tmp_path, monkeypatch):
    store = _store(tmp_path / "data.zarr")
    seq = zarr.open_group(store, mode="a")["human/seq"]
    seq[0] = (np.asarray(seq[0]) + 1) % NUM_BASES
    results = _run_ranks(tmp_path, store, "dna_mismatch", monkeypatch)

    _assert_failed_without_datasets(results)
    assert [result["scans"] for result in results] == [1, 0], results
    assert results[0]["error"] == results[1]["error"]
    for result in results:
        assert result["error"]["type"] == "ValueError"
        assert "Dataset validation failed on rank 0" in result["error"]["message"]
        assert "does not match stored seq" in result["error"]["message"]


@pytest.mark.parametrize("mismatch", ["scope", "version"])
def test_ranks_reject_different_scope_or_version_before_dna_scan(tmp_path, monkeypatch, mismatch):
    species = ("human", "mouse") if mismatch == "scope" else ("human",)
    store = _store(tmp_path / "data.zarr", species)
    results = _run_ranks(tmp_path, store, mismatch, monkeypatch)

    _assert_failed_without_datasets(results)
    assert [result["scans"] for result in results] == [0, 0], results
    assert results[0]["error"] == results[1]["error"]
    for result in results:
        assert result["error"]["type"] == "ValueError"
        assert "different dataset versions or species" in result["error"]["message"]


def test_leader_hash_delay_times_out_both_ranks_without_hanging(tmp_path, monkeypatch):
    store = _store(tmp_path / "data.zarr")
    results = _run_ranks(tmp_path, store, "timeout", monkeypatch)

    _assert_failed_without_datasets(results)
    assert [result["scans"] for result in results] == [1, 0], results
    assert results[0]["hash_delay"] >= _HASH_DELAY > _VALIDATION_TIMEOUT
    for result in results:
        assert result["elapsed"] < _SETUP_TIMEOUT_BOUND, result
        # The waiting follower times out; the delayed leader can instead see its
        # peer's closed connection. Neither is a successful validation receipt.
        message = result["error"]["message"].lower()
        assert any(text in message for text in ("timed out", "timeout", "connection closed", "connection reset")), (
            result
        )
    assert results[1]["elapsed"] >= _VALIDATION_TIMEOUT, results


@pytest.mark.parametrize("scenario", ["session_error", "state_error", "annotation_error"])
def test_rank_local_failures_abort_every_rank(tmp_path, monkeypatch, scenario):
    store = _store(tmp_path / "data.zarr")
    results = _run_ranks(tmp_path, store, scenario, monkeypatch)
    _assert_failed_without_datasets(results)
    assert results[0]["error"] == results[1]["error"]
    assert "rank-local" in results[0]["error"]["message"]


def test_lightning_ddp_fits_after_one_coordinated_dna_scan(tmp_path, monkeypatch):
    store = _store(tmp_path / "data.zarr")
    results = _run_ranks(tmp_path, store, "lightning", monkeypatch)
    assert [result["scans"] for result in results] == [1, 0], results
    for result in results:
        assert result["error"] is None, result
        assert result["steps"] == 1
        assert result["weight"] != 1
        assert result["report"]["completed"]
    assert results[0]["weight"] == results[1]["weight"]


@pytest.mark.skipif(
    not dist.is_nccl_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason=f"NCCL distributed support and {_WORLD_SIZE} CUDA devices are required",
)
def test_lightning_ddp_fits_on_two_gpus_over_nccl(tmp_path, monkeypatch):
    """The Gloo fit above, on two CUDA ranks: the validation group stays Gloo, the fit uses NCCL."""
    store = _store(tmp_path / "data.zarr")
    results = _run_ranks(tmp_path, store, "lightning", monkeypatch, backend="nccl")
    assert [result["scans"] for result in results] == [1, 0], results
    for result in results:
        assert result["error"] is None, result
        assert result["device"], result
        assert result["steps"] == 1
        assert result["weight"] != 1
        assert result["report"]["completed"]
    assert results[0]["weight"] == results[1]["weight"]


def test_certificate_does_not_bypass_rank_local_task_requirements(tmp_path, monkeypatch):
    store = _store(tmp_path / "data.zarr")  # No target kind declaration.
    validation.finalize_dataset(store)
    results = _run_ranks(tmp_path, store, "task_requirements", monkeypatch)
    _assert_failed_without_datasets(results)
    assert [result["scans"] for result in results] == [0, 0]
    assert results[0]["error"] == results[1]["error"]
    assert "rank 1" in results[0]["error"]["message"]
    assert "target_kind" in results[0]["error"]["message"]
