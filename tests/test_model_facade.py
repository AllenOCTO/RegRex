"""Tests for the ``RegRexModel`` interactive facade and ``regrex.load``."""

import importlib
from unittest.mock import patch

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


def test_dataset_builder_public_export():
    import regrex
    from regrex import DatasetBuilder
    from regrex.data.dataset_builder import DatasetBuilder as DatasetBuilderImplementation

    assert DatasetBuilder is DatasetBuilderImplementation
    assert regrex.DatasetBuilder is DatasetBuilder


@pytest.mark.parametrize(
    ("name", "module_name"),
    [
        ("BenchmarkExperiment", "regrex.experiments.benchmark"),
        ("DatasetBuilder", "regrex.data.dataset_builder"),
        ("GenerationExperiment", "regrex.experiments.generation"),
        ("InterpretationExperiment", "regrex.experiments.interpretation"),
        ("RegRexModel", "regrex.model_facade"),
        ("TrainingExperiment", "regrex.experiments.training"),
        ("VariantEffectExperiment", "regrex.experiments.variant_effects"),
        ("load", "regrex.model_facade"),
    ],
)
def test_public_exports_resolve_lazily_and_cache(name: str, module_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import regrex

    expected = getattr(importlib.import_module(module_name), name)
    monkeypatch.delitem(regrex.__dict__, name, raising=False)
    assert name in regrex.__all__
    assert name not in vars(regrex)

    with patch("importlib.import_module", wraps=importlib.import_module) as import_module:
        assert getattr(regrex, name) is expected
        assert getattr(regrex, name) is expected
        import_module.assert_called_once_with(module_name)


def test_missing_required_workflow_propagates_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import regrex

    monkeypatch.setitem(
        regrex._LAZY_ATTRS,
        "MissingWorkflow",
        ("regrex.workflow_that_is_not_installed", "MissingWorkflow"),
    )

    with pytest.raises(ModuleNotFoundError, match="regrex.workflow_that_is_not_installed"):
        getattr(regrex, "MissingWorkflow", None)


def test_unknown_workflow_behaves_like_missing_attribute() -> None:
    import regrex

    assert getattr(regrex, "UnknownWorkflow", None) is None
    with pytest.raises(AttributeError, match="UnknownWorkflow"):
        assert regrex.UnknownWorkflow is None
