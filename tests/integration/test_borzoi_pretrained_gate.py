"""Pinned-real-checkpoint gate for verified Borzoi pretrained loading.

The published ``johahi/borzoi-replicate-0`` stores its trained head as ``human_head.*``; the
installed ``borzoi-pytorch`` names heads ``_heads.<species>.*``, and its own loader silently
keeps random heads. This gate loads the pinned artifact through the public routes, the zoo
name (``rr.Model.from_checkpoint``, which ``load_model`` and checkpoint references share) and
the CLI's ``model=borzoi_pretrained`` Hydra config, and checks before any cast or device move:

- the downloaded file's SHA-256 and the recorded artifact identity and audit;
- every live trunk, buffer and head tensor equals the pinned file's tensor exactly;
- only the human head exists, and a mouse request fails before the model runs.

Then one fp32 CUDA forward (TF32 off) is compared with an expectation computed independently:
the live trunk's embedding passed through the pinned head tensors. The separate mouse artifact
gets the same checks with the species reversed. ``heavy``: each artifact is ~750 MB.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path

import hydra
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from safetensors.torch import load_file

import regrex as rr
from regrex.models.borzoi import BorzoiWrapper

HUMAN_REPO = "johahi/borzoi-replicate-0"
HUMAN_REVISION = "521db103372769581b8d1d616e6a3b496da490c5"  # pinned in conf/checkpoint/borzoi_replicate_0.yaml
HUMAN_SHA256 = "d839593c3350bc3aea93b7a6d1fc3ce2b1629e0f4322ecb3c6b6743d14932f75"
MOUSE_REPO = "johahi/borzoi-replicate-0-mouse"
MOUSE_REVISION = "ca6b2a7645e22dc59fe5fcb4f50bb10c1e4d4a73"
MOUSE_SHA256 = "4e5dd67d1f58696457347d7dbe36f55b612d518bc32288f8c6da9f5d54bbb986"
TRACKS = {"human": 7611, "mouse": 2608}
SAVED_TENSORS = 215
REPO_ROOT = Path(__file__).resolve().parents[2]
_ON_GPU = torch.cuda.is_available()
BORZOI_HEAVY = pytest.mark.heavy(
    "downloads a pinned pretrained Borzoi artifact (~750 MB) from the Hugging Face Hub and runs the "
    "full model at 524,288 bp in fp32 on CUDA"
)


def _pinned(repo: str, revision: str, sha256: str) -> dict[str, torch.Tensor]:
    """The pinned file's tensors, keyed as RegRex names them (``_heads.<species>.*``), after checking its hash."""
    path = Path(hf_hub_download(repo, "model.safetensors", revision=revision))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == sha256, f"{repo}@{revision} model.safetensors is {digest}, not the pinned {sha256}"
    saved = load_file(str(path), device="cpu")
    assert len(saved) == SAVED_TENSORS
    renamed = {}
    for key, value in saved.items():
        species, sep, rest = key.partition("_head.")
        renamed[f"_heads.{species}.{rest}" if sep and species in TRACKS else key] = value
    return renamed


def _assert_verified(wrapper: BorzoiWrapper, pinned: dict[str, torch.Tensor], species: str, revision: str, sha: str):
    record = wrapper.pretrained_load
    assert record is not None and record["audit"] == "verified"
    assert record["artifact"]["resolved_revision"] == revision and record["artifact"]["weights_sha256"] == sha
    assert record["verified_tensors"] == SAVED_TENSORS
    # The record names the borzoi-pytorch distribution that is installed (a PyPI release records no VCS commit).
    assert record["dependency"]["package"] == "borzoi-pytorch"
    assert record["dependency"]["version"] == metadata.version("borzoi-pytorch")
    assert {name: head["tracks"] for name, head in record["heads"].items()} == {species: TRACKS[species]}
    assert wrapper.output_heads == {species: TRACKS[species]} and list(wrapper.model._heads) == [species]
    assert list(wrapper.target_names) == [species] and len(wrapper.target_names[species]) == TRACKS[species]
    live = wrapper.model.state_dict()
    assert set(live) == set(pinned)
    differing = [key for key, value in pinned.items() if not torch.equal(live[key], value)]
    assert differing == [], f"live tensors differ from the pinned file: {differing[:5]}"


def _gpu_forward_matches_pinned_head(wrapper, pinned, species: str, absent: str, request) -> None:
    calls: list[int] = []
    wrapper.model.conv_dna.register_forward_hook(lambda *_: calls.append(1))
    x = F.one_hot(torch.from_numpy(np.random.default_rng(0).integers(0, 4, wrapper.input_length)), 4).float()[None]
    with pytest.raises(ValueError, match=f"Species '{absent}' not in model outputs"):
        wrapper.forward_onehot(x, species=absent)
    assert calls == []  # rejected before any head ran

    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        wrapper = wrapper.eval().to("cuda")
        x = x.to("cuda")
        with torch.no_grad():
            predictions = wrapper.forward_onehot(x, species=species)
            embedding = wrapper.model.final_joined_convs(wrapper.model.get_embs_after_crop(x.transpose(1, 2)))
            weight, bias = (pinned[f"_heads.{species}.{name}"].to("cuda") for name in ("weight", "bias"))
            expected = F.softplus(F.conv1d(embedding.float(), weight, bias)).transpose(1, 2)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    assert predictions.shape == (1, wrapper.output_bins, TRACKS[species]) and predictions.dtype == torch.float32
    assert torch.isfinite(predictions).all() and predictions.std() > 0
    torch.testing.assert_close(predictions, expected, rtol=0, atol=0)
    request.node.user_properties += [
        ("device", torch.cuda.get_device_name()),
        ("dtype_policy", "fp32 weights compared exactly on CPU before .to('cuda'); fp32 forward, TF32 off"),
        ("peak_gpu_bytes", torch.cuda.max_memory_allocated()),
    ]


@pytest.mark.slow
@BORZOI_HEAVY
@pytest.mark.skipif(not _ON_GPU, reason="a CUDA device is required")
def test_pretrained_human_borzoi_through_public_routes(request):
    pinned = _pinned(HUMAN_REPO, HUMAN_REVISION, HUMAN_SHA256)

    # Python and CLI zoo route: zoo name -> conf/checkpoint/borzoi_replicate_0.yaml -> verified loader.
    zoo = rr.Model.from_checkpoint("borzoi-pretrained").module
    assert isinstance(zoo, BorzoiWrapper)
    _assert_verified(zoo, pinned, "human", HUMAN_REVISION, HUMAN_SHA256)
    assert zoo.pretrained_load["artifact"]["requested_revision"] == HUMAN_REVISION

    # CLI model config route: model=borzoi_pretrained instantiates conf/model/borzoi_pretrained.yaml.
    cli = hydra.utils.instantiate(OmegaConf.load(REPO_ROOT / "conf" / "model" / "borzoi_pretrained.yaml"))
    _assert_verified(cli, pinned, "human", HUMAN_REVISION, HUMAN_SHA256)
    del cli

    _gpu_forward_matches_pinned_head(zoo, pinned, "human", "mouse", request)


@pytest.mark.slow
@BORZOI_HEAVY
@pytest.mark.skipif(not _ON_GPU, reason="a CUDA device is required")
def test_pretrained_mouse_borzoi_artifact(request):
    pinned = _pinned(MOUSE_REPO, MOUSE_REVISION, MOUSE_SHA256)
    wrapper = BorzoiWrapper.from_pretrained(MOUSE_REPO, revision=MOUSE_REVISION)
    _assert_verified(wrapper, pinned, "mouse", MOUSE_REVISION, MOUSE_SHA256)
    _gpu_forward_matches_pinned_head(wrapper, pinned, "mouse", "human", request)
