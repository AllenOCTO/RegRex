"""Tests for the interactive contribution-score facade method."""

import pytest
import torch

from regrex.data.sequence_data import SequenceData
from regrex.interpretation import contribution_scores
from regrex.model_facade import RegRexModel
from tests.interpretation.conftest import LinearScalarModel

SEQ_LEN = 64
NUM_TRACKS = 3


@pytest.fixture()
def model() -> LinearScalarModel:
    m = LinearScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
    m.eval()
    return m


@pytest.fixture()
def sequences(model: LinearScalarModel) -> SequenceData:
    torch.manual_seed(0)
    return SequenceData.from_model(["A" * SEQ_LEN, "C" * SEQ_LEN], model=model)


class TestRegRexModelContributionScores:
    def test_delegates_to_pure_core(self, model, sequences):
        facade_scores, facade_onehot = RegRexModel(model).contribution_scores(
            sequences,
            target_idx=0,
            method="saliency_map",
        )
        direct_scores, direct_onehot = contribution_scores(
            model,
            sequences,
            target_idx=0,
            method="saliency_map",
        )

        torch.testing.assert_close(facade_scores, direct_scores)
        torch.testing.assert_close(facade_onehot, direct_onehot)
