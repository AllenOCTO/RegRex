"""The published Borzoi loads with its own head weights, and RegRex's heads reproduce upstream Borzoi.

RegRex builds upstream ``borzoi_pytorch.Borzoi`` and keeps the heads as ``model._heads.<species>``.
These checks load the real ``johahi/borzoi-replicate-0`` artifact at a pinned Hub commit:

* every tensor in ``model.safetensors`` is the wrapper's tensor, with ``human_head.*`` held as
  ``model._heads.human.*`` (no head is left freshly initialized);
* the wrapper's human output equals upstream ``Borzoi.forward`` on the same sequence.
"""

from pathlib import Path

import pytest
import torch

from regrex.models.borzoi import BorzoiWrapper
from regrex.utils.sequence_encoding import NUM_BASES

REPO = "johahi/borzoi-replicate-0"
REVISION = "521db103372769581b8d1d616e6a3b496da490c5"  # Hub commit of the accepted weights
WEIGHTS_FILE = "model.safetensors"
PRETRAINED_HEAVY = pytest.mark.heavy(
    f"downloads the pretrained Borzoi weights (~750 MB) from the Hugging Face Hub ({REPO}) and runs the "
    "full model at 524,288 bp twice: several GB of GPU memory, slow on a CPU"
)
pytestmark = [pytest.mark.slow, PRETRAINED_HEAVY]


@pytest.fixture(scope="module")
def artifact() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPO, revision=REVISION, allow_patterns=["config.json", WEIGHTS_FILE]))


def test_every_saved_tensor_is_loaded(artifact: Path) -> None:
    from safetensors.torch import load_file

    saved = load_file(str(artifact / WEIGHTS_FILE))
    assert {key for key in saved if "head" in key} == {"human_head.weight", "human_head.bias"}
    wrapper = BorzoiWrapper.from_pretrained(str(artifact))
    assert wrapper.output_heads == {"human": saved["human_head.weight"].shape[0]}
    live = wrapper.state_dict()
    expected = {f"model.{key.replace('human_head.', '_heads.human.')}": tensor for key, tensor in saved.items()}
    assert set(expected) <= set(live), sorted(set(expected) - set(live))
    differing = sorted(key for key, tensor in expected.items() if not torch.equal(live[key], tensor))
    assert not differing, f"{len(differing)} tensors differ from {WEIGHTS_FILE}, e.g. {differing[:5]}"


def test_human_output_matches_upstream_forward(artifact: Path) -> None:
    from borzoi_pytorch import Borzoi

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(0)
    wrapper = BorzoiWrapper.from_pretrained(str(artifact)).to(device).eval()
    tokens = torch.randint(0, NUM_BASES, (1, wrapper.input_length), generator=generator)
    with torch.no_grad():
        got = wrapper(tokens.to(device))["human"].cpu()
    del wrapper

    upstream = Borzoi.from_pretrained(str(artifact)).to(device).eval()
    onehot = torch.nn.functional.one_hot(tokens, NUM_BASES).float().transpose(1, 2).to(device)  # (B, 4, L)
    with torch.no_grad():
        expected = upstream(onehot, is_human=True).transpose(1, 2).cpu()  # (B, output_bins, C)

    assert got.shape == expected.shape == (1, 6144, 7611)
    torch.testing.assert_close(got, expected)
