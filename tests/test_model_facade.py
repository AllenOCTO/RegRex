"""Tests for the ``RegRexModel`` interactive facade and ``regrex.load``."""

import pandas as pd
import pytest
import torch

from regrex.data.variant_data import VariantData
from regrex.model_facade import RegRexModel, load
from regrex.utils.sequence_encoding import NUM_BASES
from tests.interpretation.conftest import LinearScalarModel

SEQ_LEN = 16
NUM_TRACKS = 2


@pytest.fixture()
def model() -> LinearScalarModel:
    m = LinearScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
    m.eval()
    return m


@pytest.fixture()
def variant_data() -> VariantData:
    torch.manual_seed(1)
    wt = torch.randint(0, NUM_BASES, (2, SEQ_LEN), dtype=torch.int64)
    alt = wt.clone()
    alt[:, 0] = (wt[:, 0] + 1) % NUM_BASES
    meta = pd.DataFrame({"chrom": ["1", "1"], "pos": [10, 20], "ref": ["A", "A"], "alt": ["C", "C"]})
    return VariantData(wt_sequences=wt, alt_sequences=alt, metadata_df=meta, input_length=SEQ_LEN)


class TestRegRexModel:
    def test_wraps_model_and_exposes_properties(self, model):
        facade = RegRexModel(model)
        assert facade.model is model
        assert facade.target_names == model.target_names
        assert facade.input_length == SEQ_LEN

    def test_predict_variants_delegates_to_compute_core(self, model, variant_data):
        facade_result = RegRexModel(model).predict_variants(variant_data, batch_size=2, device="cpu")
        assert list(facade_result.table["target_name"].unique()) or facade_result.table.empty
        assert len(facade_result.table) == len(variant_data)

    def test_predict_variant_requires_single_variant(self, model, variant_data):
        with pytest.raises(ValueError, match="exactly one variant"):
            RegRexModel(model).predict_variant(variant_data)

    def test_predict_variant_returns_single_row(self, model, variant_data):
        single = variant_data[:1]
        result = RegRexModel(model).predict_variant(single)
        assert len(result.table) == 1


class TestLoad:
    def test_load_delegates_to_model_zoo(self, monkeypatch, model):
        calls = {}

        def fake_load_model(name, **kwargs):
            calls["args"] = (name, kwargs)
            return model

        monkeypatch.setattr("regrex.models.model_zoo.load_model", fake_load_model)
        facade = load("some-model", device="cpu")

        assert isinstance(facade, RegRexModel)
        assert facade.model is model
        assert calls["args"] == (
            "some-model",
            {
                "device": "cpu",
                "mode": "eval",
                "cache_dir": None,
                "registry_path": None,
                "s3_kwargs": None,
                "hf_token": None,
            },
        )


def test_missing_lazy_workflow_behaves_like_missing_attribute(monkeypatch):
    import regrex

    monkeypatch.setitem(
        regrex._LAZY_ATTRS,
        "MissingWorkflow",
        ("regrex.workflow_that_is_not_installed", "MissingWorkflow"),
    )

    assert getattr(regrex, "MissingWorkflow", None) is None
