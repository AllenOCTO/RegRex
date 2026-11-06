"""Three public GPU workflows witnessed end to end: pretrained finetuning, DDP and inference.

Each case runs the documented user path, never a stand-in for it, and checks the result against
an expectation computed outside that path:

- **Pretrained finetuning**: ``Model("enformer", checkpoint="enformer_official", head=...)`` through
  ``Training.run`` at Enformer's native 196,608 bp window. The backbone it starts from is compared
  tensor by tensor with the pinned Hugging Face file; after the fit only the new head has changed, the
  logged ``val__loss`` is the Poisson NLL of the best weights on the validation rows, and the best
  checkpoint reloads to the same state and predictions.
- **Distributed training**: a user's rank script (``tests/integration/training_run_witness.py``)
  runs ``Training.run`` with the packaged ``trainer=ddp`` setup on two devices; Lightning launches
  the second rank the way it does for any script. Both ranks' observations are checked: placement,
  disjoint sample shards, all-reduced gradients, identical parameters, one checkpoint that both
  ranks reload. Gloo ranks on the CPU run everywhere; NCCL ranks need two CUDA devices.
- **GPU inference**: the inference guide's ``EnformerWrapper.from_pretrained`` + ``SequenceData``
  path on CUDA in fp32, compared with the upstream ``enformer_pytorch`` model fed its own one-hot
  encoding, with the same weights on the CPU, and with the ``Model`` declaration API.

The pretrained weights are pinned to one immutable Hub commit by revision and content hash
(``ENFORMER_REVISION``, ``ENFORMER_SHA256``). The public loaders take no revision, so each pretrained
module they produce is compared tensor by tensor with that file and the cases fail if the Hub
default drifts. The pretrained cases are ``heavy`` (they download ~1 GB of weights) and run only with
``--run-heavy``; the nightly Beaker job is the CI run that passes it. ``record_property`` puts the
device, precision, tolerances observed and peak memory into the JUnit report of that job.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from huggingface_hub import hf_hub_download

import regrex as rr
import regrex.experiments as rexp
from regrex._config import _config_path
from regrex.data import SequenceData
from regrex.data.storage.annotation_access import add_split
from regrex.data.storage.target_storage import publish_target_metadata
from regrex.models.enformer import EnformerWrapper
from regrex.models.head_adapters import EnformerAdapter
from tests.data.store_helpers import make_store
from tests.integration import training_run_witness as witness

ENFORMER_REPO = "EleutherAI/enformer-official-rough"
ENFORMER_CHECKPOINT = "enformer_official"  # conf/checkpoint/enformer_official.yaml -> ENFORMER_REPO
ENFORMER_FILE = "pytorch_model.bin"
ENFORMER_REVISION = "affe5713ae9017460706a44108289b13c5fee16c"  # Hub commit of the accepted weights (2022-06-12)
ENFORMER_SHA256 = "99b09d602e195d89c7d4debe144bb2f43907ba0d74006e97098e99d9171c439c"  # of ENFORMER_FILE at that commit
ENFORMER_IDENTITY = f"{ENFORMER_REPO}@{ENFORMER_REVISION} {ENFORMER_FILE} sha256:{ENFORMER_SHA256}"
ENFORMER_INPUT_LENGTH, ENFORMER_OUTPUT_BINS, ENFORMER_BIN_SIZE, ENFORMER_HUMAN_TRACKS = 196_608, 896, 128, 5313
TRACKS = witness.TRACKS
REPO_ROOT = Path(__file__).resolve().parents[2]
_ON_GPU = torch.cuda.is_available()
# Bounded runs: no W&B, no plotting callbacks. With a CUDA device the packaged trainer defaults
# (`accelerator: auto`, `precision: bf16-mixed`) stay in force; without one the fit is CPU fp32.
OVERRIDES = (
    "~logger",
    *(() if _ON_GPU else ("trainer.accelerator=cpu", "trainer.precision=32")),
    "trainer.devices=1",
    "trainer.enable_progress_bar=false",
    "trainer.enable_model_summary=false",
    "data.pin_memory=false",
    "matmul_precision=null",
    "callbacks.correlation_heatmap=null",
    "callbacks.visualize_tracks=null",
)
PRETRAINED_HEAVY = pytest.mark.heavy(
    f"downloads the pretrained Enformer weights (~1 GB) from the Hugging Face Hub ({ENFORMER_REPO}) "
    "and runs the full 251M-parameter model at 196,608 bp: ~5 GB of GPU memory, slow on a CPU"
)
_DDP_WORLD_SIZE = 2
_DDP_TIMEOUT = 900  # two interpreters import torch and Lightning, then one short fit


def _split_data(
    root: Path, name: str, n_train: int, n_val: int, input_length: int, output_bins: int
) -> tuple[str, rr.Data]:
    """A synthetic single-species store whose ``fold_0`` split puts the first rows in training."""
    store = make_store(
        root / f"{name}.zarr",
        species="human",
        n_sequences=n_train + n_val,
        input_length=input_length,
        output_bins=output_bins,
        track_ids=TRACKS,
    )
    add_split(store, "human", "fold_0", ["train"] * n_train + ["val"] * n_val, description="Synthetic fold.")
    publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
    return store, rr.Data(store).select(species="human").split("fold_0")


def _changed(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> set[str]:
    assert before.keys() == after.keys()
    return {name for name, value in before.items() if not torch.equal(value, after[name])}


def _assert_same_state(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor], label: str) -> None:
    assert actual.keys() == expected.keys(), label
    differing = sorted(n for n in expected if not torch.equal(actual[n].cpu(), expected[n].cpu()))
    assert not differing, f"{label}: {len(differing)} tensors differ, e.g. {differing[:5]}"


def _canonical_names(module: torch.nn.Module) -> dict[str, str]:
    """Every parameter and buffer name of ``module``, aliases included, mapped to its first name.

    ``network_state`` keeps one entry per tensor under that first name; a state dict (and the
    Hub file) also lists a tensor under the other submodules that share it.
    """
    first: dict[int, str] = {}
    canonical: dict[str, str] = {}
    for name, tensor in [
        *module.named_parameters(remove_duplicate=False),
        *module.named_buffers(remove_duplicate=False),
    ]:
        canonical[name] = first.setdefault(id(tensor), name)
    return canonical


def _pinned_pretrained_tensors() -> dict[str, torch.Tensor]:
    """The accepted pretrained weights: ``ENFORMER_FILE`` at the immutable Hub commit ``ENFORMER_REVISION``,
    verified by content hash. The public loaders resolve the Hub's mutable default revision and take no
    revision argument, so every module they load is compared with these tensors (:func:`_assert_pinned_weights`)
    and the tests fail, instead of following, if the default moves."""
    path = Path(hf_hub_download(ENFORMER_REPO, ENFORMER_FILE, revision=ENFORMER_REVISION))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    assert digest.hexdigest() == ENFORMER_SHA256, f"{path} is not the pinned file: sha256 {digest.hexdigest()}"
    return torch.load(path, map_location="cpu", weights_only=True)


def _assert_pinned_weights(
    state: dict[str, torch.Tensor], module: torch.nn.Module, prefix: str, pinned: dict[str, torch.Tensor], label: str
) -> dict[str, str]:
    """Every tensor of the pinned file is in ``state`` (``module``'s deduplicated tensors; the pretrained network
    sits under ``prefix``) with its pinned value. Returns the state name of each pinned tensor."""
    canonical = _canonical_names(module)
    names = {name: canonical[f"{prefix}{name}"] for name in pinned}
    missing = sorted(set(names.values()) - state.keys())
    assert not missing, f"{label}: {len(missing)} pinned tensors are not in the state, e.g. {missing[:3]}"
    _assert_same_state({name: state[names[name]] for name in pinned}, pinned, label)
    return names


@pytest.fixture(autouse=True)
def _release_probe():
    """Drop the last probe after each test: it holds the full state snapshots (~2 GB for Enformer)."""
    yield
    witness.FitProbe.latest = None


def _loopback_interface() -> str | None:
    """The loopback interface name (``lo`` on Linux, ``lo0`` on macOS), if the OS reports one."""
    names = {name for _, name in socket.if_nameindex()}
    return next((name for name in ("lo", "lo0") if name in names), None)


def _record(request: pytest.FixtureRequest, **properties: object) -> None:
    """Put evidence into the JUnit report as test-case properties (what ``record_property`` does, minus
    its warning that the ``xunit2`` schema does not define them; pytest writes them regardless)."""
    request.node.user_properties.extend(properties.items())


def _poisson_nll(config, predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """The configured ``torch.nn.PoissonNLLLoss`` of ``predictions``, computed with the functional API."""
    assert config["_target_"] == "torch.nn.PoissonNLLLoss", config
    return float(
        F.poisson_nll_loss(
            predictions.double(),
            targets.double(),
            log_input=config["log_input"],
            full=config["full"],
            reduction=config["reduction"],
        )
    )


# --------------------------------------------------------------------------------------------------
# Pretrained finetuning
# --------------------------------------------------------------------------------------------------


@pytest.mark.slow
@PRETRAINED_HEAVY
def test_pretrained_enformer_head_finetune_through_training_run(tmp_path, request):
    n_train, n_val = 4, 2
    _, data = _split_data(tmp_path, "finetune", n_train, n_val, ENFORMER_INPUT_LENGTH, ENFORMER_OUTPUT_BINS)
    model = rr.Model("enformer", checkpoint=ENFORMER_CHECKPOINT, head="enformer", data=data)  # built by the run
    started = time.monotonic()
    training = rexp.Training(
        model=model,
        data=data,
        task="profile_regression",
        max_epochs=1,
        batch_size=2,
        num_workers=0,
        augment=[],
        output_dir=tmp_path / "run",
        overrides=[*OVERRIDES, *witness.probe_overrides(tmp_path / "probe"), "+callbacks.fit_probe.save_tensors=false"],
    )
    result = training.run()
    module = model.module
    assert result.model is model
    assert type(module) is EnformerAdapter and type(module.base_model) is EnformerWrapper
    assert (module.input_length, module.output_bins, module.bin_size) == (
        ENFORMER_INPUT_LENGTH,
        ENFORMER_OUTPUT_BINS,
        ENFORMER_BIN_SIZE,
    )
    head = tuple(module.freezing_structure["head"])

    # The fit started from the accepted weights: at fit start, before any update, every tensor of the
    # pinned Hub file is in the backbone unchanged (the probe records that state on the rank itself).
    probe = json.loads((tmp_path / "probe" / witness.PROBE_FILE.format(rank=0)).read_text())
    assert witness.FitProbe.latest is not None
    initial = witness.FitProbe.latest.tensors["state_start"]
    pinned = _pinned_pretrained_tensors()
    backbone = _assert_pinned_weights(initial, module, "base_model.model.", pinned, "pretrained initialization")
    head_names = {n for n in initial if n.startswith(head)}
    assert head_names and not any(name.startswith(head) for name in backbone.values())

    # Observed inside the fit: placement, precision, finite losses and gradients of the head only.
    assert (probe["world_size"], probe["num_devices"], probe["network"]) == (1, 1, "EnformerAdapter")
    assert probe["device"].startswith("cuda" if _ON_GPU else "cpu"), probe["device"]
    assert probe["precision"] == ("bf16-mixed" if _ON_GPU else "32-true"), probe["precision"]
    assert probe["global_step"] == n_train // 2 == len(probe["losses"]) == len(probe["grad_steps"])
    assert all(math.isfinite(loss) for loss in probe["losses"]), probe["losses"]
    for step in probe["grad_steps"]:
        assert step["finite"] and 0 < step["norm"] < math.inf, step
        assert set(step["with_grad"]) == head_names, set(step["with_grad"]) ^ head_names
    assert sorted(sum(probe["train_batches"], [])) == list(range(n_train))
    assert sorted(sum(probe["val_batches"], [])) == list(range(n_train, n_train + n_val))

    # The head trained; every backbone parameter and buffer (normalization statistics included) is
    # still the published value, and only the head was trainable.
    final = witness.network_state(module)
    trainable = {n for n, p in module.named_parameters() if p.requires_grad}
    assert trainable == head_names
    assert _changed(initial, final) == head_names
    _assert_pinned_weights(final, module, "base_model.model.", pinned, "frozen backbone after the fit")
    head_parameters = sum(p.numel() for n, p in module.named_parameters() if n in head_names)
    assert head_parameters == 2 * module.base_model.model.dim * len(TRACKS) + len(TRACKS)

    # The best checkpoint reloads to the same state, tracks, geometry and predictions.
    reloaded = result.load_model("best").module
    assert type(reloaded) is EnformerAdapter
    assert list(reloaded.target_names) == list(module.target_names) == list(TRACKS)
    assert (reloaded.input_length, reloaded.output_bins) == (ENFORMER_INPUT_LENGTH, ENFORMER_OUTPUT_BINS)
    _assert_same_state(witness.network_state(reloaded), final, "reloaded best checkpoint")
    device = torch.device("cuda" if _ON_GPU else "cpu")
    val = torch.as_tensor(data.seq()[n_train:]).to(device)
    module.to(device).eval()
    reloaded.to(device).eval()
    with torch.no_grad():
        predictions = module(val)
        torch.testing.assert_close(reloaded(val), predictions)
    assert predictions.shape == (n_val, ENFORMER_OUTPUT_BINS, len(TRACKS))
    assert torch.isfinite(predictions).all() and (predictions >= 0).all() and predictions.std(dim=1).min() > 0

    # The logged validation loss is the configured Poisson NLL of those weights on the validation
    # rows. bf16-mixed validation inside the fit differs from this fp32 recomputation by ~1e-5
    # relative (observed), far under the 1% allowed.
    targets = torch.as_tensor(data.target()[n_train:]).to(device)
    expected = _poisson_nll(result.config["loss"], predictions, targets)
    tolerance = 1e-2 if probe["precision"] == "bf16-mixed" else 1e-3
    assert math.isfinite(result.metrics["val__loss"])
    assert result.metrics["val__loss"] == pytest.approx(expected, rel=tolerance), (
        result.metrics["val__loss"],
        expected,
    )

    _record(
        request,
        checkpoint=ENFORMER_IDENTITY,
        device=probe["device_name"] or probe["device"],
        precision=probe["precision"],
        trainable_parameters=head_parameters,
        val_loss=f"logged {result.metrics['val__loss']:.6f} recomputed {expected:.6f}",
        peak_memory_mb=probe["peak_memory_mb"],
        elapsed_s=round(time.monotonic() - started, 1),
    )


# --------------------------------------------------------------------------------------------------
# Distributed training through a user's script
# --------------------------------------------------------------------------------------------------


def _tiny_enformer_config_dir(root: Path) -> Path:
    """The packaged ``model/enformer.yaml`` at reduced width (74k parameters) as ``model/tiny_enformer.yaml``."""
    config = yaml.safe_load((Path(_config_path()) / "model" / "enformer.yaml").read_text())
    width = {"dim": 48, "dim_divisible_by": 8, "depth": 1, "heads": 2, "attn_dim_key": 8}
    geometry = {
        "input_length": witness.INPUT_LENGTH,
        "output_bins": witness.OUTPUT_BINS,
        "target_length": witness.OUTPUT_BINS,
    }
    (root / "conf" / "model").mkdir(parents=True)
    (root / "conf" / "model" / f"{witness.MODEL_CONFIG}.yaml").write_text(
        yaml.safe_dump({**config, **width, **geometry})
    )
    return root / "conf"


def _run_rank_script(out: Path, store: str, conf: Path, val_start: int, backend: str) -> str:
    """Run the rank script as a user would, in its own session; kill the whole session on timeout."""
    command = [
        sys.executable,
        "-m",
        witness.__name__,
        f"--store={store}",
        f"--conf={conf}",
        f"--output-dir={out}",
        f"--val-start={val_start}",
        f"--world-size={_DDP_WORLD_SIZE}",
        *(["--cpu"] if backend == "gloo" else []),
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    # Keep Gloo's rendezvous on the loopback interface (a multi-homed host may otherwise pick an
    # interface that does not route to itself) unless the caller already chose one.
    if "GLOO_SOCKET_IFNAME" not in env and (loopback := _loopback_interface()) is not None:
        env["GLOO_SOCKET_IFNAME"] = loopback
    if backend == "gloo":
        env["CUDA_VISIBLE_DEVICES"] = ""
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(
            timeout=_DDP_TIMEOUT
        )  # the launched rank inherits the pipe, so this joins it too
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        pytest.fail(f"the DDP fit did not finish within {_DDP_TIMEOUT}s (deadlock?):\n{output[-4000:]}")
    assert process.returncode == 0, output[-6000:]
    return output


def _ddp_backends() -> list:
    cuda_ready = dist.is_nccl_available() and torch.cuda.device_count() >= _DDP_WORLD_SIZE
    return [
        pytest.param("gloo", marks=pytest.mark.slow),
        pytest.param(
            "nccl",
            marks=pytest.mark.skipif(
                not cuda_ready, reason=f"NCCL distributed support and {_DDP_WORLD_SIZE} CUDA devices are required"
            ),
        ),
    ]


@pytest.mark.parametrize("backend", _ddp_backends())
def test_training_run_trains_a_real_model_on_two_ranks(tmp_path, request, backend):
    n_train, n_val, batch_size = 8, 4, 4
    store, data = _split_data(tmp_path, "ddp", n_train, n_val, witness.INPUT_LENGTH, witness.OUTPUT_BINS)
    conf = _tiny_enformer_config_dir(tmp_path)
    out = tmp_path / backend
    started = time.monotonic()
    _run_rank_script(out, store, conf, n_train, backend)
    elapsed = time.monotonic() - started

    ranks = range(_DDP_WORLD_SIZE)
    probes = [json.loads((out / "probe" / witness.PROBE_FILE.format(rank=r)).read_text()) for r in ranks]
    tensors = [torch.load(out / "probe" / witness.TENSOR_FILE.format(rank=r), weights_only=False) for r in ranks]
    results = [json.loads((out / witness.RESULT_FILE.format(rank=r)).read_text()) for r in ranks]
    finals = [torch.load(out / f"final-rank{r}.pt", weights_only=False) for r in ranks]

    # Both ranks executed, each in its own process on its own device, in the packaged DDP setup.
    for rank, probe, result in zip(ranks, probes, results, strict=True):
        assert (probe["global_rank"], probe["local_rank"], probe["world_size"]) == (rank, rank, _DDP_WORLD_SIZE)
        assert (probe["num_devices"], probe["strategy"], probe["backend"]) == (_DDP_WORLD_SIZE, "DDPStrategy", backend)
        assert probe["network"] == "EnformerWrapper" and probe["pid"] == result["pid"]
        assert (result["rank"], result["world_size"]) == (rank, _DDP_WORLD_SIZE)
        if backend == "nccl":
            assert probe["device"] == f"cuda:{rank}" and probe["precision"] == "bf16-mixed"
        else:
            assert probe["device"] == "cpu" and probe["precision"] == "32-true"
    assert len({probe["pid"] for probe in probes}) == _DDP_WORLD_SIZE

    # Sample coverage follows the distributed sampler: each rank gets ceil(N / world) rows, the
    # shards are disjoint and together cover every row of the split (N is divisible here, so no
    # row is repeated to pad a shard).
    for split, rows, count in (("train", range(n_train), n_train), ("val", range(n_train, n_train + n_val), n_val)):
        shards = [sum(probe[f"{split}_batches"], []) for probe in probes]
        assert all(len(shard) == math.ceil(count / _DDP_WORLD_SIZE) for shard in shards), shards
        assert not set(shards[0]) & set(shards[1]) and sorted(shards[0] + shards[1]) == list(rows), shards
    assert all(len(batch) == batch_size for probe in probes for batch in probe["train_batches"])
    assert all(probe["global_step"] == n_train // (batch_size * _DDP_WORLD_SIZE) for probe in probes)

    # Synchronized optimization: the ranks start from the same weights, see finite all-reduced
    # gradients that agree exactly, and end with identical parameters that differ from the start.
    start, end = [t["state_start"] for t in tensors], [t["state_end"] for t in tensors]
    _assert_same_state(start[1], start[0], "initial state across ranks")
    for step, (grads0, grads1) in enumerate(zip(tensors[0]["grads"], tensors[1]["grads"], strict=True)):
        _assert_same_state(grads1, grads0, f"all-reduced gradients at step {step}")
        assert probes[0]["grad_steps"][step]["finite"] and probes[1]["grad_steps"][step]["finite"]
        assert probes[0]["grad_steps"][step]["norm"] > 0
    assert all(math.isfinite(loss) for probe in probes for loss in probe["losses"])
    _assert_same_state(end[1], end[0], "trained state across ranks")
    changed = _changed(start[0], end[0])
    assert {n for n in changed if not n.endswith(("running_mean", "running_var", "num_batches_tracked"))}
    assert all(t.item() == probes[0]["global_step"] for n, t in end[0].items() if n.endswith("num_batches_tracked"))

    # Validation evidence is aggregated across ranks: both report the same val__loss, which is the
    # configured Poisson NLL of the best weights over all validation rows (both shards).
    assert results[0]["metrics"]["val__loss"] == results[1]["metrics"]["val__loss"]
    val_loss = results[0]["metrics"]["val__loss"]
    assert math.isfinite(val_loss)
    best = Path(results[0]["best_checkpoint"])
    checkpoint = torch.load(best, map_location="cpu", weights_only=False)
    assert results[0]["loss"] == results[1]["loss"]
    targets = torch.as_tensor(data.target()[n_train:])
    expected = _poisson_nll(results[0]["loss"], finals[0]["predictions"], targets)
    assert val_loss == pytest.approx(expected, rel=1e-2 if backend == "nccl" else 1e-3), (val_loss, expected)

    # One checkpoint set, identical on both ranks, that both ranks restore and reload to the same
    # predictions. (Which rank wrote a file is not observed; a second writer would normally leave a
    # versioned duplicate, which is rejected.)
    assert results[0]["best_checkpoint"] == results[1]["best_checkpoint"] and best.is_file()
    assert results[0]["artifacts"] == results[1]["artifacts"]
    written = sorted(p.name for p in (out / "run" / "checkpoints").glob("*.ckpt"))
    assert written == results[0]["artifacts"], written
    assert not any(re.search(r"-v\d+\.ckpt$", name) for name in written), written  # no versioned duplicate
    saved = {k.removeprefix("model."): v for k, v in checkpoint["state_dict"].items() if k.startswith("model.")}
    assert end[0].keys() <= saved.keys()  # a state dict also lists aliased submodules under their other names
    saved = {n: saved[n] for n in end[0]}
    _assert_same_state(saved, end[0], "checkpoint versus rank 0 at the end of training")
    for rank, final, result in zip(ranks, finals, results, strict=True):
        _assert_same_state(final["state_final"], saved, f"rank {rank} after the run")
        torch.testing.assert_close(final["reloaded_predictions"], final["predictions"])
        assert (result["target_names"], result["input_length"], result["output_bins"]) == (
            list(TRACKS),
            witness.INPUT_LENGTH,
            witness.OUTPUT_BINS,
        )
        assert result["network"] == "EnformerWrapper" and result["model_device"] == "cpu"
    torch.testing.assert_close(finals[1]["predictions"], finals[0]["predictions"])
    assert finals[0]["predictions"].shape == (n_val, witness.OUTPUT_BINS, len(TRACKS))
    assert torch.isfinite(finals[0]["predictions"]).all() and finals[0]["predictions"].std() > 0

    _record(
        request,
        devices=", ".join(str(p["device_name"] or p["device"]) for p in probes),
        precision=probes[0]["precision"],
        val_loss=f"logged {val_loss:.6f} recomputed {expected:.6f}",
        peak_memory_mb=", ".join(str(p["peak_memory_mb"]) for p in probes),
        elapsed_s=round(elapsed, 1),
    )


# --------------------------------------------------------------------------------------------------
# GPU inference
# --------------------------------------------------------------------------------------------------


def _random_dna(length: int, seed: int) -> str:
    return "".join(np.random.default_rng(seed).choice(list("ACGT"), size=length))


@pytest.mark.slow
@PRETRAINED_HEAVY
@pytest.mark.skipif(not _ON_GPU, reason="a CUDA device is required")
def test_pretrained_enformer_inference_on_cuda_matches_independent_references(request):
    from enformer_pytorch.data import str_to_one_hot
    from enformer_pytorch.modeling_enformer import from_pretrained as upstream_from_pretrained

    pinned = _pinned_pretrained_tensors()
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # fp32 means fp32 here
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        # The inference guide's path: pretrained wrapper, SequenceData geometry, forward_onehot on CUDA.
        model = EnformerWrapper.from_pretrained(model_name=ENFORMER_REPO).eval().to("cuda")
        _assert_pinned_weights(witness.network_state(model), model, "model.", pinned, "EnformerWrapper.from_pretrained")
        full, short = _random_dna(ENFORMER_INPUT_LENGTH, seed=1), _random_dna(131_072, seed=2)
        seqs = SequenceData.from_model([full, short], model=model)
        onehot = seqs.prepare_onehot()
        mask = seqs.content_mask
        assert (
            onehot.shape == (2, ENFORMER_INPUT_LENGTH, 4)
            and onehot.device.type == "cuda"
            and onehot.dtype == torch.float32
        )
        assert mask.shape == (2, ENFORMER_INPUT_LENGTH) and mask.dtype == torch.bool
        assert mask[0].all() and int(mask[1].sum()) == len(short)
        left = int(mask[1].numpy().argmax())
        assert left == (ENFORMER_INPUT_LENGTH - len(short)) // 2 and mask[1, left : left + len(short)].all()
        content, fill = onehot[1][mask[1].to(onehot.device)], onehot[1][~mask[1].to(onehot.device)]
        assert torch.equal(content.sum(dim=1), torch.ones(len(short), device=onehot.device))
        assert torch.equal(fill, torch.full_like(fill, 0.25))  # padding is uniform, by the encoding contract

        with torch.no_grad():
            predictions = model.forward_onehot(onehot, species="human")
        assert (
            predictions.shape == (2, ENFORMER_OUTPUT_BINS, ENFORMER_HUMAN_TRACKS) and predictions.dtype == torch.float32
        )
        assert torch.isfinite(predictions).all() and (predictions >= 0).all()
        assert predictions.std(dim=1).min() > 0 and not torch.allclose(predictions[0], predictions[1])

        # Track identity and order: the human head's names are the published targets table's rows, in
        # order, each named by its description and its unique identifier (descriptions repeat).
        names = model.target_names["human"]
        table = pd.read_csv(str(files("regrex.data") / "enformer_targets" / "targets_human.txt"), sep="\t")
        assert len(table) == ENFORMER_HUMAN_TRACKS
        expected = [
            f"{description.replace(' ', '_').replace(':', '_')}__{identifier}"
            for description, identifier in zip(table["description"], table["identifier"], strict=True)
        ]
        assert list(names) == expected

        # Sample order: the batch reversed gives the predictions reversed.
        with torch.no_grad():
            reversed_predictions = model.forward_onehot(onehot.flip(0), species="human")
        torch.testing.assert_close(reversed_predictions.flip(0), predictions)

        # Reference 1: the upstream enformer_pytorch model at the pinned commit, loaded and encoded by
        # upstream code; the padded window is the centre-padded string with upstream's uniform "." fill.
        upstream = upstream_from_pretrained(ENFORMER_REPO, use_tf_gamma=True, revision=ENFORMER_REVISION)
        upstream = upstream.eval().to("cuda")
        padded = "." * left + short + "." * (ENFORMER_INPUT_LENGTH - left - len(short))
        upstream_input = str_to_one_hot([full, padded]).to("cuda")
        torch.testing.assert_close(upstream_input, onehot)
        with torch.no_grad():
            upstream_predictions = upstream(upstream_input, head="human")
        upstream_abs = float((upstream_predictions - predictions).abs().max())
        torch.testing.assert_close(predictions, upstream_predictions, rtol=1e-4, atol=1e-3)
        del upstream

        # Reference 2: the Model API resolves the same checkpoint name to the same predictions.
        declared = rr.Model.from_checkpoint(ENFORMER_CHECKPOINT).module.eval().to("cuda")
        assert type(declared) is EnformerWrapper
        _assert_pinned_weights(witness.network_state(declared), declared, "model.", pinned, "Model.from_checkpoint")
        with torch.no_grad():
            torch.testing.assert_close(declared.forward_onehot(onehot, species="human"), predictions)
        del declared
        peak = torch.cuda.max_memory_allocated() / 2**20

        # Reference 3: the same weights and input on the CPU in fp32. CUDA and CPU accumulate in
        # different orders, so the outputs agree to about 1e-3 relative, not bitwise.
        cpu_onehot, cpu_model = onehot.cpu(), model.cpu()
        with torch.no_grad():
            cpu_predictions = cpu_model.forward_onehot(cpu_onehot, species="human")
        gpu_predictions = predictions.cpu()
        cpu_abs = float((cpu_predictions - gpu_predictions).abs().max())
        cpu_rel = float(((cpu_predictions - gpu_predictions).abs() / gpu_predictions.abs().clamp_min(1e-2)).max())
        torch.testing.assert_close(gpu_predictions, cpu_predictions, rtol=1e-3, atol=1e-2)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32

    _record(
        request,
        checkpoint=ENFORMER_IDENTITY,
        device=torch.cuda.get_device_name(0),
        precision="fp32, TF32 disabled",
        max_abs_diff_vs_upstream=upstream_abs,
        max_abs_diff_vs_cpu=cpu_abs,
        max_rel_diff_vs_cpu=cpu_rel,
        peak_memory_mb=round(peak, 1),
        elapsed_s=round(time.monotonic() - started, 1),
    )
