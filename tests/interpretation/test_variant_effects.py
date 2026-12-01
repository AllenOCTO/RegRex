"""The library scoring path takes a BaseModel directly and is what the public API returns."""

import numpy as np
import pandas as pd
import pytest
import torch

import regrex
from regrex.data.inputs.variant_data import VariantData
from regrex.interpretation.variant_effects import VariantEffects, predict_variant_effects
from tests.interpretation.conftest import ConvScalarModel

SEQ_LEN = 32


def _variants() -> VariantData:
    ref = torch.tensor([[0, 1, 2, 3] * 8, [3, 2, 1, 0] * 8], dtype=torch.long)
    alt = ref.clone()
    alt[:, 15] = (alt[:, 15] + 1) % 4
    return VariantData(ref, alt, pd.DataFrame({"variant_id": ["a", "b"]}))


def test_scores_a_base_model_and_matches_the_public_api():
    torch.manual_seed(0)
    model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=3).eval()

    effects = predict_variant_effects(model, _variants(), tracks=[2, 0], reduce_bins="mean", batch_size=1)

    with torch.no_grad():
        expected_ref = model(_variants().wt_sequences).mean(dim=1)[:, [2, 0]]
        expected_alt = model(_variants().alt_sequences).mean(dim=1)[:, [2, 0]]
    assert isinstance(effects, VariantEffects)
    assert effects.tracks == ("track_2", "track_0")
    np.testing.assert_allclose(effects.reference, expected_ref.numpy(), rtol=1e-5)
    np.testing.assert_allclose(effects.delta, (expected_alt - expected_ref).numpy(), rtol=1e-5, atol=1e-7)

    public = regrex.score_variants(
        regrex.Model.from_module(model), _variants(), tracks=[2, 0], reduce_bins="mean", batch_size=1
    )
    assert regrex.VariantEffects is VariantEffects
    np.testing.assert_array_equal(public.delta, effects.delta)
    pd.testing.assert_frame_equal(public.to_dataframe(), effects.to_dataframe())


def test_window_length_must_match_the_model():
    model = ConvScalarModel(seq_len=SEQ_LEN * 2, num_tracks=1).eval()
    with pytest.raises(ValueError, match="differs from model input length"):
        predict_variant_effects(model, _variants())
