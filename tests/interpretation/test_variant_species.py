"""Species routing and track labels for variant scores and per-bin profiles."""

import pytest
import torch

import regrex
from regrex.data.inputs.variant_data import VariantData
from regrex.interpretation.variant_effects import predict_variant_effects, predict_variant_profiles
from tests.interpretation.conftest import MultiSpeciesModel


class _TwoHeads(MultiSpeciesModel):
    def __init__(self):
        super().__init__(seq_len=4)
        self._target_names = {"human": ["liver", "brain"], "mouse": ["brain", "liver"]}

    def forward(self, x):
        signal = x[:, :1].float()
        return {
            "human": torch.stack((10 + signal, 20 + 2 * signal), dim=-1),
            "mouse": torch.stack((100 + 3 * signal, 200 + 4 * signal), dim=-1),
        }


@pytest.mark.parametrize("public", [False, True], ids=["library", "api"])
@pytest.mark.parametrize("species, ref, alt", [("human", [10, 20], [11, 22]), ("mouse", [200, 100], [204, 103])])
def test_variant_predictions_select_species_and_keep_requested_track_order(public, species, ref, alt):
    model = _TwoHeads()
    pairs = VariantData.from_sequences(["AAAA"], ["CAAA"], input_length=model.input_length)
    tracks = ["liver", "brain"]
    if public:
        wrapped = regrex.Model.from_module(model)
        scores = regrex.score_variants(wrapped, pairs, tracks=tracks, species=species)
        profiles = regrex.variant_profiles(wrapped, pairs, tracks=tracks, species=species)
    else:
        scores = predict_variant_effects(model, pairs, tracks=tracks, species=species)
        profiles = predict_variant_profiles(model, pairs, tracks=tracks, species=species)
    for result in (scores, profiles):
        assert result.tracks == tuple(tracks)
    for allele, expected in (("reference", ref), ("alternate", alt)):
        values = torch.tensor([expected], dtype=torch.float32)
        torch.testing.assert_close(torch.from_numpy(getattr(scores, allele)), values)
        torch.testing.assert_close(torch.from_numpy(getattr(profiles, allele)), values.unsqueeze(1))


@pytest.mark.parametrize("output_kind", ["unlabeled", "missing", "wrong_width"])
def test_variant_scoring_rejects_ambiguous_or_inconsistent_species_output(output_kind):
    class InvalidHeads(_TwoHeads):
        def forward(self, x):
            outputs = super().forward(x)
            if output_kind == "unlabeled":
                return outputs["human"]
            if output_kind == "missing":
                return {"human": outputs["human"]}
            return {"mouse": outputs["mouse"][:, :, :1]}

    pairs = VariantData.from_sequences(["AAAA"], ["CAAA"], input_length=4)
    with pytest.raises(ValueError, match="mouse"):
        predict_variant_effects(InvalidHeads(), pairs, species="mouse", tracks="brain")
