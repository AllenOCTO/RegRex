"""Regression tests for evaluation prediction cache invalidation."""

import json
from pathlib import Path

import lightning as L
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import regrex
from regrex.evaluation.predictor import predict_and_cache
from regrex.models.base import BaseModel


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


class _PredictionDataModule(L.LightningDataModule):
    """Data module exposing one deterministic test split."""

    def __init__(self) -> None:
        super().__init__()
        self.test_dataset = _PredictionDataset()

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, batch_size=2)


class _CountingModel(BaseModel):
    """Model whose output and invocation count expose cache reuse."""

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
    return bundles["test"].preds


def test_matching_identity_reuses_cache(tmp_path: Path) -> None:
    model = _CountingModel()
    datamodule = _PredictionDataModule()
    config = {"table_path": str(tmp_path / "data.csv")}
    Path(config["table_path"]).write_text("sequence,target\nAAAA,0\n")

    first = _predict(model, datamodule, tmp_path / "cache", config)
    second = _predict(model, datamodule, tmp_path / "cache", config)

    assert model.calls == 1
    torch.testing.assert_close(torch.from_numpy(second), torch.from_numpy(first))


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
        cache_metadata=metadata,
    )

    with caplog.at_level("ERROR", logger="regrex.evaluation.prediction_cache"):
        _predict(model, datamodule, cache_dir, config)

    assert model.calls == 2
    assert "cached predictions must have shape (N, output_bins, C)" in caplog.text
