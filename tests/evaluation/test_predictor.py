"""Regression tests for evaluation prediction caching and species/head identity."""

import json
from pathlib import Path

import lightning as L
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import regrex
from regrex.data.loading.zarr_dataset import collate_multispecies_random
from regrex.evaluation.prediction_cache import PredBundle, _cache_path
from regrex.evaluation.predictor import _collapse_to_scalar, _HeadSelectingModel, masked_bin_mean, predict_and_cache
from regrex.models.base import BaseModel, ModelConstraints, model_output_geometry
from regrex.utils.sequence_utils import content_mask_for_padding
from tests.models.test_alphagenome_wrapper import mock_alphagenome_cls  # noqa: F401
from tests.models.test_head_builder import _MEAN, _attach, ag_wrapper  # noqa: F401
from tests.training.test_support_mask import _tiny_dilated_cnn


class _PredictionDataset(Dataset):
    """Small deterministic dataset for prediction cache tests."""

    def __init__(self) -> None:
        self.sequences = torch.zeros((2, 4), dtype=torch.long)
        self.targets = torch.zeros((2, 1, 1))
        self.indices = [0, 1]
        self.celltype_names = ["track_0"]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "seq": self.sequences[index],
            "target": self.targets[index],
            "content_mask": torch.ones(4, dtype=torch.bool),
        }


class _PaddedScalarDataset(Dataset):
    """Three 16-bp rows whose content masks come from recorded fill lengths, not nucleotides.

    Row 0 is all content, row 1 keeps content only in its last four bases (the centre base is
    fill), and row 2 is all fill.
    """

    LEFT_PAD = np.array([0, 12, 16])
    RIGHT_PAD = np.array([0, 0, 0])
    LENGTH = 16

    def __init__(self) -> None:
        self.content = torch.from_numpy(content_mask_for_padding(self.LEFT_PAD, self.RIGHT_PAD, self.LENGTH))
        self.sequences = torch.zeros((3, self.LENGTH), dtype=torch.long)
        self.targets = torch.ones((3, 1, 2))
        self.indices = [0, 1, 2]
        self.celltype_names = ["a", "b"]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"seq": self.sequences[index], "target": self.targets[index], "content_mask": self.content[index]}


class _PredictionDataModule(L.LightningDataModule):
    """Data module exposing one deterministic test split."""

    def __init__(self, dataset: Dataset | None = None) -> None:
        super().__init__()
        self.test_dataset = _PredictionDataset() if dataset is None else dataset

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, batch_size=2)


class _CountingModel(BaseModel):
    """Model whose output and invocation count expose cache reuse."""

    constraints = ModelConstraints("scalar", bin_size=4)

    def __init__(self, value: float = 1.0, scale: float = 1.0) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(value))
        self.scale = scale
        self.output_activation: torch.nn.Module = torch.nn.Identity()
        self.calls = 0
        self.names = ["track_0"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        output = (self.weight * self.scale).expand(x.shape[0], 1, 1)
        return self.output_activation(output)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        return self.weight.expand(x.shape[0], 1, 1)

    @property
    def target_names(self) -> list[str]:
        return self.names

    @property
    def input_length(self) -> int:
        return 4

    @property
    def bin_size(self) -> int:
        return 4

    @property
    def output_bins(self) -> int:
        return 1


class _TensorHeadModel(BaseModel):
    constraints = ModelConstraints("scalar", bin_size=4)

    def __init__(self, target_names: list[str] | dict[str, list[str]]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.names = target_names
        self.calls = 0
        self.output_names = next(iter(target_names.values())) if isinstance(target_names, dict) else target_names

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.weight.expand(x.shape[0], 1, len(self.output_names))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        return self.weight.expand(x.shape[0], 1, len(self.output_names))

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        return self.names

    @property
    def input_length(self) -> int:
        return 4

    @property
    def bin_size(self) -> int:
        return 4

    @property
    def output_bins(self) -> int:
        return 1


class _MultiSpeciesDataset(Dataset):
    """Two rows per species unless ``rows`` says otherwise; bundles omit exhausted species."""

    def __init__(self, vocabularies: dict[str, list[str]], rows: dict[str, int] | None = None) -> None:
        self.celltype_names = {species: list(names) for species, names in vocabularies.items()}
        self.track_counts = {species: len(names) for species, names in vocabularies.items()}
        self.species_list = list(vocabularies)
        self.dataset_sizes = rows or dict.fromkeys(vocabularies, 2)
        self.sequences = torch.zeros((max(self.dataset_sizes.values()), 4), dtype=torch.long)
        self.indices = list(range(len(self.sequences)))

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict[str, dict[str, torch.Tensor]]:
        return {
            species: {
                "seq": self.sequences[index],
                "target": torch.zeros((1, n_tracks)),
                "content_mask": torch.ones(4, dtype=torch.bool),
            }
            for species, n_tracks in self.track_counts.items()
            if index < self.dataset_sizes[species]
        }


class _MultiSpeciesDataModule(L.LightningDataModule):
    def __init__(self, vocabularies: dict[str, list[str]], rows: dict[str, int] | None = None) -> None:
        super().__init__()
        self.test_dataset = _MultiSpeciesDataset(vocabularies, rows)

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, batch_size=2, collate_fn=collate_multispecies_random)


class _MultiHeadModel(BaseModel):
    constraints = ModelConstraints("scalar", bin_size=4)

    def __init__(self, vocabularies: dict[str, list[str]] | list[str]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.names = vocabularies
        self.calls = 0

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self.calls += 1
        heads = self.names if isinstance(self.names, dict) else {"head": self.names}
        return {
            species: (self.weight * float(offset + 1)).expand(x.shape[0], 1, len(names))
            for offset, (species, names) in enumerate(heads.items())
        }

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        raise NotImplementedError

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        return self.names

    @property
    def input_length(self) -> int:
        return 4

    @property
    def bin_size(self) -> int:
        return 4

    @property
    def output_bins(self) -> int:
        return 1


def _predict_multi(
    model: BaseModel,
    datamodule: _MultiSpeciesDataModule,
    cache_dir: Path,
    species_list: list[str] | None,
    use_cache: bool = True,
) -> dict[str | tuple[str, str], PredBundle]:
    return predict_and_cache(
        model=model,
        datamodule=datamodule,
        entry_name="multi_entry",
        splits=["test"],
        device=torch.device("cpu"),
        cache_dir=cache_dir,
        species_list=species_list,
        use_cache=use_cache,
        model_reference="multi-model.ckpt",
        data_config={"seed": 42},
    )


def _predict(
    model: _CountingModel,
    datamodule: _PredictionDataModule,
    cache_dir: Path,
    data_config: dict[str, object],
    model_reference: str = "test-model.ckpt",
) -> np.ndarray:
    """Run the shared test prediction and return its predictions."""
    bundles = predict_and_cache(
        model=model,
        datamodule=datamodule,
        entry_name="test_entry",
        splits=["test"],
        device=torch.device("cpu"),
        cache_dir=cache_dir,
        model_reference=model_reference,
        data_config=data_config,
    )
    assert set(bundles) == {"test"}
    assert bundles["test"].split == "test"
    assert bundles["test"].species is None
    return bundles["test"].preds


def test_scalar_evaluation_keeps_declared_geometry_through_routing(tmp_path: Path) -> None:
    """A real pooled model keeps its scalar geometry through evaluation routing (#607).

    Every evaluation route wraps the model, so the wrapper must carry the declared
    geometry; otherwise target preparation refuses the one-bin output. The pooled
    prediction is supported by any recorded content, so the row whose centre base is
    fill stays supervised and only the all-fill row is masked out.
    """
    model = _tiny_dilated_cnn()
    assert model_output_geometry(model) == "scalar"
    assert model_output_geometry(_HeadSelectingModel(model, None)) == "scalar"

    dataset = _PaddedScalarDataset()
    bundles = predict_and_cache(
        model=model,
        datamodule=_PredictionDataModule(dataset),
        entry_name="scalar_entry",
        splits=["test"],
        device=torch.device("cpu"),
        cache_dir=tmp_path,
        model_reference="scalar-model.ckpt",
        data_config={"seed": 0},
    )
    bundle = bundles["test"]
    assert bundle.preds.shape == (3, 1, 2)

    supported = dataset.content.any(dim=1).numpy()
    np.testing.assert_array_equal(supported, [True, True, False])
    assert not dataset.content[1, dataset.LENGTH // 2 - 1], "row 1 must have fill at the centre base"
    np.testing.assert_array_equal(bundle.mask[:, 0, :], np.repeat(supported[:, None], 2, axis=1))


def test_routing_wrapper_keeps_attached_head_geometry(ag_wrapper) -> None:  # noqa: F811
    """An attached scalar head resolves by module type; routing must not lose that."""
    attached = _attach(ag_wrapper, _MEAN)
    assert model_output_geometry(attached) == "scalar"
    assert model_output_geometry(_HeadSelectingModel(attached, None)) == "scalar"


def test_scalar_collapse_ignores_excluded_values() -> None:
    """Excluded bins may hold NaN; the bin average selects valid bins instead of multiplying by the mask."""
    values = np.array([[[1.0], [np.nan]], [[np.nan], [np.nan]]])
    mask = np.array([[[True], [False]], [[False], [False]]])
    collapsed = _collapse_to_scalar(values, mask)
    np.testing.assert_array_equal(collapsed, [[1.0], [0.0]])


def test_masked_bin_mean_reports_support_and_excludes_nonfinite_bins() -> None:
    """Means use only valid bins, counts expose unequal support, and no-support rows are 0 with count 0."""
    values = np.array(
        [
            [[1.0, 10.0], [3.0, np.inf], [np.nan, 20.0]],  # track 0: bins 0,1 valid; track 1: bins 0,2 valid
            [[5.0, 1.0], [np.nan, np.nan], [np.inf, 3.0]],  # track 0: bin 0 only; track 1: bins 0,2 valid
            [[np.nan, 0.0], [np.nan, 0.0], [np.nan, 0.0]],  # track 0: no support; track 1: zero signal
        ],
        dtype=np.float32,
    )
    mask = np.array(
        [[[1, 1], [1, 0], [0, 1]], [[1, 1], [0, 0], [0, 1]], [[0, 1], [0, 1], [0, 1]]],
        dtype=np.float32,
    )
    means, counts = masked_bin_mean(values, mask, dtype=np.float64)
    np.testing.assert_array_equal(counts, [[2, 2], [1, 2], [0, 3]])
    np.testing.assert_allclose(means, [[2.0, 15.0], [5.0, 2.0], [0.0, 0.0]])
    assert means.dtype == np.float64
    assert np.array_equal(_collapse_to_scalar(values, mask), means)
    with pytest.raises(ValueError, match=r"share one \(N, output_bins, C\) shape"):
        masked_bin_mean(values, mask[:, :1])


def test_routing_wrapper_does_not_invent_geometry() -> None:
    """A model without declared geometry stays undeclared through the wrapper."""

    class _Undeclared(_CountingModel):
        constraints = None

    assert model_output_geometry(_HeadSelectingModel(_Undeclared(), None)) is None


def test_matching_identity_reuses_cache(tmp_path: Path) -> None:
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    config = {"table_path": str(tmp_path / "data.csv")}
    Path(config["table_path"]).write_text("sequence,target\nAAAA,0\n")

    first = _predict(model, datamodule, tmp_path / "cache", config)
    second = _predict(model, datamodule, tmp_path / "cache", config)

    assert model.calls == 1
    torch.testing.assert_close(torch.from_numpy(second), torch.from_numpy(first))


def test_changed_dataset_vocabulary_rejected_before_cache_reuse(tmp_path: Path) -> None:
    """The pairing contract holds for every entry, so a cached bundle never hides a renamed track."""
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    arguments = {
        "model": model,
        "datamodule": datamodule,
        "entry_name": "paired",
        "splits": ["test"],
        "device": torch.device("cpu"),
        "cache_dir": tmp_path,
        "data_config": {"seed": 42},
    }
    predict_and_cache(**arguments)
    datamodule.test_dataset.celltype_names = ["another_cell_type"]
    with pytest.raises(ValueError, match="vocabulary/order mismatch"):
        predict_and_cache(**arguments)
    assert model.calls == 1


def test_reordered_same_width_vocabulary_rejected_before_inference(tmp_path: Path) -> None:
    """Same names in another order are a mismatch; nothing aligns tracks by position."""
    model = _TensorHeadModel(["a", "b"])
    dataset = _PaddedScalarDataset()
    dataset.celltype_names = ["b", "a"]
    with pytest.raises(ValueError, match=r"vocabulary/order mismatch.*\['b', 'a'\].*\['a', 'b'\]"):
        predict_and_cache(
            model=model,
            datamodule=_PredictionDataModule(dataset),
            entry_name="reordered",
            splits=["test"],
            device=torch.device("cpu"),
            cache_dir=tmp_path,
            data_config={"seed": 42},
        )
    assert not any(tmp_path.glob("*.npz"))


def test_dataset_without_vocabulary_is_rejected(tmp_path: Path) -> None:
    """A dataset must bind its tracks by name; the check never invents names from positions."""
    model = _CountingModel()
    dataset = _PredictionDataset()
    del dataset.celltype_names
    with pytest.raises(ValueError, match="declares no ordered track vocabulary"):
        predict_and_cache(
            model=model,
            datamodule=_PredictionDataModule(dataset),
            entry_name="unbound",
            splits=["test"],
            device=torch.device("cpu"),
            cache_dir=tmp_path,
            data_config={"seed": 42},
        )
    assert model.calls == 0


def test_cache_metadata_does_not_persist_data_config(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    _predict(
        _CountingModel(),
        _PredictionDataModule(),
        cache_dir,
        {"service_token": "sensitive-value"},
    )

    with np.load(cache_dir / "test_entry__test.npz", allow_pickle=False) as data:
        metadata_raw = data["cache_metadata"].item()
    metadata = json.loads(metadata_raw)

    assert "sensitive-value" not in metadata_raw
    assert set(metadata) == {"schema_version", "fingerprint"}


def test_missing_data_identity_disables_cache_reuse(tmp_path: Path) -> None:
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    arguments = {
        "model": model,
        "datamodule": datamodule,
        "entry_name": "test_entry",
        "splits": ["test"],
        "device": torch.device("cpu"),
        "cache_dir": tmp_path / "cache",
    }

    predict_and_cache(**arguments)
    predict_and_cache(**arguments)

    assert model.calls == 2


def test_changed_model_state_recomputes_cache(tmp_path: Path) -> None:
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    config: dict[str, object] = {"seed": 42}
    _predict(model, datamodule, tmp_path / "cache", config)

    with torch.no_grad():
        model.weight.fill_(2.0)
    updated = _predict(model, datamodule, tmp_path / "cache", config)

    assert model.calls == 2
    torch.testing.assert_close(torch.from_numpy(updated), torch.full((2, 1, 1), 2.0))


def test_changed_parameterless_module_recomputes_cache(tmp_path: Path) -> None:
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    config: dict[str, object] = {"seed": 42}
    _predict(model, datamodule, tmp_path / "cache", config)

    model.output_activation = torch.nn.Softplus()
    updated = _predict(model, datamodule, tmp_path / "cache", config)

    assert model.calls == 2
    expected = torch.full((2, 1, 1), torch.nn.functional.softplus(torch.tensor(1.0)))
    torch.testing.assert_close(torch.from_numpy(updated), expected)


def test_changed_constructor_config_recomputes_cache(tmp_path: Path) -> None:
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    config: dict[str, object] = {"seed": 42}
    _predict(model, datamodule, tmp_path / "cache", config)

    model.scale = 2.0
    updated = _predict(model, datamodule, tmp_path / "cache", config)

    assert model.calls == 2
    torch.testing.assert_close(torch.from_numpy(updated), torch.full((2, 1, 1), 2.0))


def test_changed_model_artifact_recomputes_cache(tmp_path: Path) -> None:
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    config: dict[str, object] = {"seed": 42}
    model_path = tmp_path / "model.ckpt"
    model_path.write_text("version one")
    _predict(model, datamodule, tmp_path / "cache", config, str(model_path))

    model_path.write_text("version two")
    _predict(model, datamodule, tmp_path / "cache", config, str(model_path))

    assert model.calls == 2


def test_changed_package_source_recomputes_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package_root = tmp_path / "regrex"
    package_root.mkdir()
    package_init = package_root / "__init__.py"
    package_init.write_text("")
    helper_source = package_root / "prediction_helper.py"
    helper_source.write_text("MASK_THRESHOLD = 0.99\n")
    monkeypatch.setattr(regrex, "__file__", str(package_init))
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    config: dict[str, object] = {"seed": 42}
    _predict(model, datamodule, tmp_path / "cache", config)

    helper_source.write_text("MASK_THRESHOLD = 0.50\n")
    _predict(model, datamodule, tmp_path / "cache", config)

    assert model.calls == 2


def test_changed_data_source_recomputes_cache(tmp_path: Path) -> None:
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    table_path = tmp_path / "data.csv"
    table_path.write_text("sequence,target\nAAAA,0\n")
    config = {"table_path": str(table_path)}
    _predict(model, datamodule, tmp_path / "cache", config)

    table_path.write_text("sequence,target\nCCCC,1\n")
    _predict(model, datamodule, tmp_path / "cache", config)

    assert model.calls == 2


def test_changed_zarr_metadata_recomputes_cache(tmp_path: Path) -> None:
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    zarr_metadata = tmp_path / "dataset.zarr" / "species" / "target" / "zarr.json"
    zarr_metadata.parent.mkdir(parents=True)
    zarr_metadata.write_text('{"shape": [2, 1, 1]}')
    config = {"zarr_root": str(tmp_path / "dataset.zarr")}
    _predict(model, datamodule, tmp_path / "cache", config)

    zarr_metadata.write_text('{"shape": [3, 1, 1]}')
    _predict(model, datamodule, tmp_path / "cache", config)

    assert model.calls == 2


def test_changed_target_vocabulary_recomputes_cache(tmp_path: Path) -> None:
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    config: dict[str, object] = {"seed": 42}
    _predict(model, datamodule, tmp_path / "cache", config)

    model.names = ["renamed_track"]
    datamodule.test_dataset.celltype_names = ["renamed_track"]
    _predict(model, datamodule, tmp_path / "cache", config)

    assert model.calls == 2


def test_changed_split_membership_recomputes_cache(tmp_path: Path) -> None:
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    config: dict[str, object] = {"seed": 42}
    _predict(model, datamodule, tmp_path / "cache", config)

    datamodule.test_dataset.indices = [1, 0]
    _predict(model, datamodule, tmp_path / "cache", config)

    assert model.calls == 2


def test_legacy_cache_without_metadata_is_recomputed(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    stale = np.full((2, 1, 1), 99.0, dtype=np.float32)
    np.savez_compressed(
        cache_dir / "test_entry__test.npz",
        preds=stale,
        targets=stale,
        mask=np.ones_like(stale),
        preds_collapsed=stale[:, 0, :],
        targets_collapsed=stale[:, 0, :],
    )
    model = _CountingModel()

    predictions = _predict(model, _PredictionDataModule(), cache_dir, {"seed": 42})

    assert model.calls == 1
    torch.testing.assert_close(torch.from_numpy(predictions), torch.ones((2, 1, 1)))


def test_malformed_cache_arrays_are_recomputed(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cache_dir = tmp_path / "cache"
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    config: dict[str, object] = {"seed": 42}
    _predict(model, datamodule, cache_dir, config)
    cache_file = cache_dir / "test_entry__test.npz"
    with np.load(cache_file, allow_pickle=False) as data:
        metadata = data["cache_metadata"].copy()
    malformed = np.ones((2, 1), dtype=np.float32)
    np.savez_compressed(
        cache_file,
        preds=malformed,
        targets=malformed,
        mask=malformed,
        preds_collapsed=malformed,
        targets_collapsed=malformed,
        split=np.array("test"),
        target_names=np.array(["track_0"], dtype=np.str_),
        species=np.array(""),
        cache_metadata=metadata,
    )

    with caplog.at_level("ERROR", logger="regrex.evaluation.prediction_cache"):
        _predict(model, datamodule, cache_dir, config)

    assert model.calls == 2
    assert "cached predictions must have shape (N, output_bins, C)" in caplog.text


def test_pred_bundle_constructor_keeps_legacy_defaults() -> None:
    arrays = np.ones((1, 1, 1), dtype=np.float32)
    bundle = PredBundle(arrays, arrays, arrays, arrays[:, 0], arrays[:, 0])

    assert bundle.split == ""
    assert bundle.target_names == []


@pytest.mark.parametrize("species", ["human/v1", r"human\v1", "../human"])
def test_species_cache_path_is_one_unique_component(tmp_path: Path, species: str) -> None:
    cache_dir = tmp_path / "cache"
    cache_file = _cache_path(cache_dir, "entry", "test", species)

    assert cache_file.parent == cache_dir
    assert "\\" not in cache_file.name
    assert cache_file != _cache_path(cache_dir, "entry", "test", "human_v1")


class TestSpeciesHeadIdentity:
    def test_unequal_head_widths_stay_separate(self, tmp_path: Path) -> None:
        vocabularies = {"hg38": ["h0", "h1", "h2"], "mm10": ["m0", "m1"]}
        model = _MultiHeadModel(vocabularies)

        bundles = _predict_multi(model, _MultiSpeciesDataModule(vocabularies), tmp_path / "cache", ["hg38", "mm10"])

        assert list(bundles) == [("test", "hg38"), ("test", "mm10")]
        human = bundles[("test", "hg38")]
        mouse = bundles[("test", "mm10")]
        assert human.preds.shape == (2, 1, 3)
        assert mouse.preds.shape == (2, 1, 2)
        assert human.target_names == vocabularies["hg38"]
        assert mouse.target_names == vocabularies["mm10"]
        torch.testing.assert_close(torch.from_numpy(human.preds), torch.ones((2, 1, 3)))
        torch.testing.assert_close(torch.from_numpy(mouse.preds), torch.full((2, 1, 2), 2.0))

    def test_unequal_species_sizes_predict_every_row(self, tmp_path: Path) -> None:
        vocabularies = {"hg38": ["h0"], "mm10": ["m0"]}
        datamodule = _MultiSpeciesDataModule(vocabularies, rows={"hg38": 3, "mm10": 1})

        bundles = _predict_multi(_MultiHeadModel(vocabularies), datamodule, tmp_path / "cache", ["hg38", "mm10"])

        assert bundles[("test", "hg38")].preds.shape[0] == 3
        assert bundles[("test", "mm10")].preds.shape[0] == 1

    def test_equal_width_heads_are_not_silently_combined(self, tmp_path: Path) -> None:
        vocabularies = {"hg38": ["shared_0", "shared_1"], "mm10": ["other_0", "other_1"]}
        model = _MultiHeadModel(vocabularies)

        bundles = _predict_multi(model, _MultiSpeciesDataModule(vocabularies), tmp_path / "cache", ["hg38", "mm10"])

        assert list(bundles) == [("test", "hg38"), ("test", "mm10")]
        assert bundles[("test", "hg38")].preds.shape[0] == 2
        assert bundles[("test", "mm10")].preds.shape[0] == 2
        assert bundles[("test", "hg38")].target_names != bundles[("test", "mm10")].target_names
        with pytest.raises(KeyError):
            bundles["test"]

    def test_each_head_caches_and_reuses_separately(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        model = _MultiHeadModel({"hg38": ["h0"], "mm10": ["m0", "m1"]})
        datamodule = _MultiSpeciesDataModule({"hg38": ["h0"], "mm10": ["m0", "m1"]})

        first = _predict_multi(model, datamodule, cache_dir, ["hg38", "mm10"])
        calls_after_first = model.calls
        second = _predict_multi(model, datamodule, cache_dir, ["hg38", "mm10"])

        assert (cache_dir / "multi_entry__test__hg38.npz").exists()
        assert (cache_dir / "multi_entry__test__mm10.npz").exists()
        assert model.calls == calls_after_first
        assert [bundle.species for bundle in second.values()] == [bundle.species for bundle in first.values()]
        assert [bundle.target_names for bundle in second.values()] == [bundle.target_names for bundle in first.values()]

    def test_missing_head_cache_recomputes_only_that_head(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        model = _MultiHeadModel({"hg38": ["h0"], "mm10": ["m0", "m1"]})
        datamodule = _MultiSpeciesDataModule({"hg38": ["h0"], "mm10": ["m0", "m1"]})
        _predict_multi(model, datamodule, cache_dir, ["hg38", "mm10"])
        calls_after_first = model.calls
        (cache_dir / "multi_entry__test__mm10.npz").unlink()

        bundles = _predict_multi(model, datamodule, cache_dir, ["hg38", "mm10"])

        assert model.calls == calls_after_first + 1
        assert [bundle.species for bundle in bundles.values()] == ["hg38", "mm10"]
        assert (cache_dir / "multi_entry__test__mm10.npz").exists()

    def test_changed_head_vocabulary_recomputes_cache(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        model = _MultiHeadModel({"hg38": ["h0"], "mm10": ["m0", "m1"]})
        datamodule = _MultiSpeciesDataModule({"hg38": ["h0"], "mm10": ["m0", "m1"]})
        _predict_multi(model, datamodule, cache_dir, ["hg38", "mm10"])
        calls_after_first = model.calls

        model.names = {"hg38": ["h0"], "mm10": ["renamed_0", "renamed_1"]}
        datamodule.test_dataset.celltype_names["mm10"] = ["renamed_0", "renamed_1"]
        bundles = _predict_multi(model, datamodule, cache_dir, ["hg38", "mm10"])

        assert model.calls > calls_after_first
        assert bundles[("test", "mm10")].target_names == ["renamed_0", "renamed_1"]

    def test_head_dataset_mismatch_rejected_before_cache_reuse(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        model = _MultiHeadModel({"hg38": ["h0"], "mm10": ["m0", "m1"]})
        datamodule = _MultiSpeciesDataModule({"hg38": ["h0"], "mm10": ["m0", "m1"]})
        _predict_multi(model, datamodule, cache_dir, ["hg38", "mm10"])
        calls_after_first = model.calls

        datamodule.test_dataset.celltype_names["mm10"] = ["m1", "m0"]
        with pytest.raises(ValueError, match="mismatch for split 'test', species 'mm10'"):
            _predict_multi(model, datamodule, cache_dir, ["hg38", "mm10"])
        assert model.calls == calls_after_first

    def test_unknown_species_is_rejected(self, tmp_path: Path) -> None:
        model = _MultiHeadModel({"hg38": ["h0"]})

        with pytest.raises(ValueError, match="have no head in the model"):
            _predict_multi(model, _MultiSpeciesDataModule({"hg38": ["h0"]}), tmp_path / "cache", ["hg38", "rn7"])

    def test_flat_vocabulary_cannot_serve_multiple_heads(self, tmp_path: Path) -> None:
        model = _TensorHeadModel(["t0", "t1"])

        with pytest.raises(ValueError, match="single flat target vocabulary"):
            _predict_multi(
                model,
                _MultiSpeciesDataModule({"hg38": ["t0", "t1"], "mm10": ["t0", "t1"]}),
                tmp_path / "cache",
                ["hg38", "mm10"],
            )

    def test_multi_head_model_requires_eval_species(self, tmp_path: Path) -> None:
        model = _MultiHeadModel({"hg38": ["h0"], "mm10": ["m0"]})

        with pytest.raises(ValueError, match="no 'eval_species'"):
            _predict_multi(model, _MultiSpeciesDataModule({"hg38": ["h0"], "mm10": ["m0"]}), tmp_path / "cache", None)

    def test_empty_eval_species_is_rejected(self, tmp_path: Path) -> None:
        model = _MultiHeadModel({"hg38": ["h0"]})

        with pytest.raises(ValueError, match="must name at least one species"):
            _predict_multi(model, _MultiSpeciesDataModule({"hg38": ["h0"]}), tmp_path / "cache", [])

    def test_duplicate_species_is_rejected(self, tmp_path: Path) -> None:
        model = _MultiHeadModel({"hg38": ["h0"], "mm10": ["m0"]})

        with pytest.raises(ValueError, match="duplicated: \\['hg38'\\]"):
            _predict_multi(
                model,
                _MultiSpeciesDataModule({"hg38": ["h0"], "mm10": ["m0"]}),
                tmp_path / "cache",
                ["hg38", "mm10", "hg38"],
            )

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_species_name_is_rejected(self, tmp_path: Path, blank: str) -> None:
        model = _MultiHeadModel({"hg38": ["h0"]})

        with pytest.raises(ValueError, match="must be non-blank names"):
            _predict_multi(model, _MultiSpeciesDataModule({"hg38": ["h0"]}), tmp_path / "cache", ["hg38", blank])

    def test_species_without_data_is_rejected(self, tmp_path: Path) -> None:
        model = _MultiHeadModel({"hg38": ["h0"], "mm10": ["m0"]})

        with pytest.raises(ValueError, match="holds no tracks for species 'mm10'"):
            _predict_multi(model, _MultiSpeciesDataModule({"hg38": ["h0"]}), tmp_path / "cache", ["hg38", "mm10"])

    def test_single_requested_species_uses_flat_vocabulary(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        model = _MultiHeadModel(["t0", "t1"])

        bundles = _predict_multi(model, _MultiSpeciesDataModule({"head": ["t0", "t1"]}), cache_dir, ["head"])

        assert set(bundles) == {"test"}
        assert bundles["test"].species == "head"
        assert bundles["test"].target_names == ["t0", "t1"]
        assert (cache_dir / "multi_entry__test__head.npz").exists()

    def test_single_requested_species_routes_tensor_output(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        model = _TensorHeadModel(["t0", "t1"])

        bundles = _predict_multi(model, _MultiSpeciesDataModule({"hg38": ["t0", "t1"]}), cache_dir, ["hg38"])

        assert model.calls == 1
        assert bundles["test"].species == "hg38"
        assert bundles["test"].target_names == ["t0", "t1"]
        torch.testing.assert_close(torch.from_numpy(bundles["test"].preds), torch.ones((2, 1, 2)))

    def test_single_dict_vocabulary_routes_tensor_output(self, tmp_path: Path) -> None:
        model = _TensorHeadModel({"hg38": ["t0"]})

        bundles = _predict_multi(model, _MultiSpeciesDataModule({"hg38": ["t0"]}), tmp_path / "cache", ["hg38"])

        assert model.calls == 1
        assert bundles["test"].target_names == ["t0"]
        torch.testing.assert_close(torch.from_numpy(bundles["test"].preds), torch.ones((2, 1, 1)))
