"""Real AlphaGenome encoder geometry behind the declared ``encoder`` cut point.

Builds the real ``alphagenome_pytorch`` ``SequenceEncoder`` with random initialization
(no weights, CPU, batch 1) inside an AlphaGenomeWrapper whose full model is mocked, so
``embed`` and the ``auto`` bin rule are checked against the actual module, not a stub.
"""

import pytest
import torch
from alphagenome_pytorch.model import SequenceEncoder

from regrex.models.alphagenome import ALPHAGENOME_ENCODER_CHANNELS, AlphaGenomeWrapper
from regrex.models.head_builder import attach_head, resolve_head_config

from .test_alphagenome_wrapper import _BIN_SIZE, _TEST_BINS, _TEST_INPUT, mock_alphagenome_cls  # noqa: F401

# All cases execute the real encoder; lightweight geometry contracts live in the wrapper tests.
pytestmark = pytest.mark.slow

_FLATTEN_AUTO = {
    "_target_": "regrex.models.readout_head.ScalarReadoutHead",
    "attach": "encoder",
    "pooling": {"_target_": "regrex.models.pooling.FlattenPool", "n_bins": "auto"},
}


@pytest.fixture(scope="module")
def real_encoder() -> SequenceEncoder:
    torch.manual_seed(0)
    return SequenceEncoder().eval()


@pytest.fixture
def wrapper(mock_alphagenome_cls, real_encoder):  # noqa: F811
    wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
    wrapper.model.encoder = real_encoder
    return wrapper


@pytest.mark.parametrize(
    ("input_length", "input_bins"),
    [(255, 2), (256, 2), (257, 3), (281, 3), (384, 3), (385, 4), (400, 4)],
)
def test_real_encoder_bins_match_declared_cut_point(wrapper, input_length, input_bins):
    with torch.no_grad():
        embedding = wrapper.embed(torch.randn(1, input_length, 4), at="encoder")

    cut = AlphaGenomeWrapper.cut_points["encoder"]
    assert embedding.shape == (1, input_bins, ALPHAGENOME_ENCODER_CHANNELS)
    assert cut.input_bins(input_length) == input_bins
    assert cut.channels == ALPHAGENOME_ENCODER_CHANNELS


@pytest.mark.parametrize(("input_length", "n_bins"), [(281, 3), (400, 4)])
def test_auto_flatten_head_runs_on_real_encoder(wrapper, input_length, n_bins):
    resolved = resolve_head_config(_FLATTEN_AUTO, AlphaGenomeWrapper, input_length=input_length)
    assert resolved["pooling"]["n_bins"] == n_bins

    model, _ = attach_head(wrapper, _FLATTEN_AUTO, num_tracks=1, input_length=input_length)
    with torch.no_grad():
        assert model.forward(torch.randint(0, 4, (1, input_length))).shape == (1, 1, 1)
